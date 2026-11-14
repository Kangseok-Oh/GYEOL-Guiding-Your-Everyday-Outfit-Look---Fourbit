"""Synthetic user simulator implementing ``contracts.simulator.UserSimulator``.

The simulator owns generated User rows, private preference profiles, session state,
and deterministic Event IDs. Product/User/Event field definitions remain owned by
``src.contracts.schemas``.

Persona behavior (configs/simulator.yaml ``personas.*.behavior``):
    like_cat               : 페르소나가 좋아하는 소분류 목록 (category_l3 값과 정확히 일치).
                             배치 생성기가 transitions.like_cat_exposure 확률로 노출 후보에 섞는다.
    like_click / no_like_click : like_cat 상품 / 그 외 상품의 view 확률 배수

transitions.like_click : 사용자 선호 대분류(연령·성별로 정한 category_l1) 상품의 view 배수.
                         like_click/no_like_click과 함께 곱한다.
position_bias.eta      : 노출 순위 효과. impression->view에 (1/position)^eta를 목록 평균 1로
                         정규화해 곱한다 (위쪽일수록 높음, 평균 클릭률 유지). 0이면 효과 없음.
    new_product_click      : now 기준 등록 new_item_window_days일 이내 상품의 view 배수
    iv/sv/vc/cp_ratio      : impression->view / search->view / view->cart / cart->purchase 배수
    price.ratio_apply      : 가격 배수 적용 단계. 1=view, 2=cart, 3=purchase
                             ("iv_ratio" 등 이름도 허용, "none"이면 미적용)
    price.like/like_ratio  : price <= like 이면 like_ratio 곱함 (0이면 미사용)
    price.hate/hate_ratio  : price >= hate 이면 hate_ratio 곱함 (0이면 미사용)
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.common.config import get_config, get_path, get_simulator_config
from src.common.seed import make_rng
from src.contracts.schemas import Event, EventType, Persona, Product, User

logger = logging.getLogger(__name__)
KST = ZoneInfo("Asia/Seoul")

# price.ratio_apply 단계 번호 -> 적용할 배수 키
PRICE_STEP_KEYS = {1: "iv_ratio", 2: "vc_ratio", 3: "cp_ratio"}
# 반응 이벤트(view/cart/purchase) 사이 최대 간격 기본값(초)
DEFAULT_REACTION_MAX_INTERVAL_SECONDS = 30
STAGE_RATIO_KEYS = ("iv_ratio", "sv_ratio", "vc_ratio", "cp_ratio")
# transitions.like_cat_exposure가 없을 때 (이전 transitions.like_click 값)
DEFAULT_LIKE_CAT_EXPOSURE = 0.5
# transitions.random_exposure가 없을 때 (카탈로그 전체 무작위 노출 비율)
DEFAULT_RANDOM_EXPOSURE = 0.3

# ---- event_id / session_id 구간 ----
# schemas는 "E/S + 숫자"만 허용하므로 접두어 문자가 아니라 숫자 구간으로 나눈다.
#   batch: E0000000001, S000001 ...            (시드 고정 재현용 순번, 10자리/6자리)
#   live : E9<실행시작ms 13자리><순번 9자리>   (23자리)
#          S9<실행시작ms 13자리><순번 9자리>
# live ID는 길이가 달라 batch 순번과 겹칠 수 없고, 실행(프로세스)마다 시작 시각이
# 달라 재시작해도 이전 live 로그와 겹치지 않는다.
IdNamespace = Literal["batch", "live"]
LIVE_ID_PREFIX = "9"
LIVE_COUNTER_DIGITS = 9
LIVE_COUNTER_MAX = 10**LIVE_COUNTER_DIGITS - 1


class SimulatorConfigError(ValueError):
    """Raised when configs/simulator.yaml cannot drive the simulator."""


def to_aware_datetime(value: Any, tz: ZoneInfo) -> datetime:
    """str/date/datetime/Timestamp를 tz-aware datetime으로 변환한다.

    tz 정보가 없으면 tz를 붙이고, 있으면 tz로 변환한다 (오프셋을 덮어쓰지 않음).
    """
    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day)
    else:
        dt = datetime.fromisoformat(str(value))
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


class SyntheticUserSimulator:
    """Generate deterministic synthetic users and recommendation-response events."""

    _last_live_ms: int = 0  # 프로세스 안에서 마지막으로 쓴 live 구간 시작 시각

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        simulator_config: dict[str, Any] | None = None,
        products: Sequence[Product] | None = None,
        *,
        id_namespace: IdNamespace = "live",
        run_started_ms: int | None = None,
    ) -> None:
        """
        id_namespace:
            "live"  (기본) 실시간 모드. 배치 로그·이전 실행과 겹치지 않는 ID를 만든다.
            "batch" 배치 로그 생성. 시드 고정 재현을 위해 1부터 순번을 매긴다.
        run_started_ms:
            live ID 구간을 정하는 실행 시작 시각(epoch ms). 테스트용으로만 지정한다.
        """
        if id_namespace not in ("batch", "live"):
            raise ValueError(f"id_namespace는 'batch' 또는 'live'여야 합니다: {id_namespace!r}")
        self.id_namespace: IdNamespace = id_namespace
        if id_namespace == "live":
            if run_started_ms is not None:
                started = int(run_started_ms)
            else:
                # 같은 프로세스에서 1ms 안에 여러 번 생성해도 구간이 겹치지 않게 한다.
                started = max(time.time_ns() // 1_000_000, SyntheticUserSimulator._last_live_ms + 1)
                SyntheticUserSimulator._last_live_ms = started
            if not 0 < started < 10**13:
                raise ValueError(f"run_started_ms 범위 오류: {started}")
            self._live_prefix = f"{LIVE_ID_PREFIX}{started:013d}"
        else:
            self._live_prefix = ""
        self.config = config if config is not None else get_config()
        self.sim_config = (
            simulator_config if simulator_config is not None else get_simulator_config()
        )
        self.rng = make_rng("simulator", int(self.config["seed"]))
        self.timezone = ZoneInfo(self.sim_config.get("date", {}).get("timezone", "Asia/Seoul"))
        self.session_timeout = timedelta(
            minutes=int(self.sim_config.get("session_timeout_minutes", 30))
        )
        self.reaction_max_interval = int(
            self.sim_config.get(
                "reaction_max_interval_seconds", DEFAULT_REACTION_MAX_INTERVAL_SECONDS
            )
        )
        if self.reaction_max_interval < 1:
            raise SimulatorConfigError("reaction_max_interval_seconds는 1 이상이어야 합니다.")
        self._event_counter = 0
        self._session_counter = 0
        self._last_session: dict[str, tuple[str, datetime]] = {}
        self._users: dict[str, User] = {}
        self._preferences: dict[str, dict[str, Any]] = {}

        self.products = list(products) if products is not None else self._load_products()
        if not self.products:
            raise ValueError("시뮬레이터에 전달된 상품 카탈로그가 비어 있습니다.")
        self.product_by_id = {p.product_id: p for p in self.products}
        if len(self.product_by_id) != len(self.products):
            raise ValueError("상품 카탈로그에 중복 product_id가 있습니다.")

        self.by_l1: dict[str, list[Product]] = {}
        self.by_l3: dict[str, list[Product]] = {}
        for product in self.products:
            self.by_l1.setdefault(product.category_l1, []).append(product)
            self.by_l3.setdefault(product.category_l3, []).append(product)

        self._validate_config()
        self._warn_unmapped_l1()
        self.transitions = self._parse_transitions()
        self.new_item_window = timedelta(
            days=int(self.sim_config["scale"].get("new_item_window_days", 7))
        )
        self.position_eta = self._parse_position_bias()
        self.behaviors = self._parse_behaviors()
        self.like_products, self._liked_ids = self._build_like_index()
        self._create_users()

    # ------------------------------------------------------------------ setup
    def _load_products(self) -> list[Product]:
        path = get_path("products", self.config)
        if not path.exists():
            raise FileNotFoundError(
                f"상품 카탈로그가 없습니다: {path}. 전처리 결과를 "
                "configs/config.yaml의 paths.products 위치에 저장하세요."
            )
        frame = pd.read_parquet(path)
        required = set(Product.model_fields)
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path}에 Product 스키마 컬럼이 없습니다: {sorted(missing)}")
        records = frame[list(Product.model_fields)].to_dict("records")
        return [Product.model_validate(row) for row in records]

    def _validate_config(self) -> None:
        scale = self.sim_config.get("scale", {})
        personas = self.sim_config.get("personas", {})
        transitions = self.sim_config.get("transitions")
        customer = self.sim_config.get("customer")
        if not isinstance(customer, dict):
            raise SimulatorConfigError(
                "configs/simulator.yaml에 customer 설정이 필요합니다 "
                "(age_group_distribution, gender_distribution, "
                "age_category_weights, category_l1_mapping 등)."
            )
        if not personas:
            raise SimulatorConfigError("personas 설정이 비어 있습니다.")
        if abs(sum(float(v["ratio"]) for v in personas.values()) - 1.0) > 1e-6:
            raise SimulatorConfigError("personas.*.ratio 합계는 1.0이어야 합니다.")
        unknown = set(personas) - {p.value for p in Persona}
        if unknown:
            raise SimulatorConfigError(f"schemas.Persona에 없는 페르소나: {sorted(unknown)}")
        if not isinstance(transitions, dict):
            raise SimulatorConfigError(
                "transitions가 null이거나 잘못되었습니다. "
                "impression_to_view, search_to_view, view_to_cart, "
                "cart_to_purchase 확률을 설정하세요."
            )
        required_transitions = {
            "impression_to_view",
            "search_to_view",
            "view_to_cart",
            "cart_to_purchase",
        }
        missing = required_transitions - set(transitions)
        if missing:
            raise SimulatorConfigError(f"transitions 누락: {sorted(missing)}")
        if int(scale.get("n_users", 0)) < 1:
            raise SimulatorConfigError("scale.n_users는 1 이상이어야 합니다.")

        # age_category_weights의 키는 모두 category_l1_mapping에 있어야 한다.
        mapping = customer.get("category_l1_mapping") or {}
        for age_group, weights in (customer.get("age_category_weights") or {}).items():
            for key in weights or {}:
                if key not in mapping:
                    raise SimulatorConfigError(
                        f"age_category_weights.{age_group}.{key}가 category_l1_mapping에 없습니다."
                    )
                if key == "gender_apparel" and not isinstance(mapping[key], dict):
                    raise SimulatorConfigError(
                        "category_l1_mapping.gender_apparel은 {F: ..., M: ...} 형태여야 합니다."
                    )

    def _warn_unmapped_l1(self) -> None:
        """category_l1_mapping 값이 카탈로그 category_l1에 없으면 경고한다.

        없는 대분류는 _make_preferences에서 선택 후보에서 빠지므로, 경고가 없으면
        해당 선호(예: '스포츠' vs 카탈로그 '스포츠웨어')가 조용히 사라진다.
        """
        mapping = self.sim_config["customer"].get("category_l1_mapping") or {}
        weights = self.sim_config["customer"].get("age_category_weights") or {}
        used_keys = {key for w in weights.values() for key, v in (w or {}).items() if float(v) > 0}
        missing: dict[str, str] = {}
        for key, target in mapping.items():
            if key not in used_keys:
                continue
            values = target.values() if isinstance(target, dict) else [target]
            for value in values:
                if value not in self.by_l1:
                    missing[str(value)] = key
        if missing:
            logger.warning(
                "category_l1_mapping 값이 카탈로그 category_l1에 없어 해당 선호가 빠집니다: %s "
                "(카탈로그 category_l1: %s)",
                ", ".join(f"{key}->{value!r}" for value, key in sorted(missing.items())),
                sorted(self.by_l1),
            )

    def _parse_position_bias(self) -> float:
        """position_bias.eta: 노출 순위 효과의 세기. 0이면 순위 효과 없음."""
        cfg = self.sim_config.get("position_bias")
        if cfg is None:
            logger.warning("position_bias 설정이 없어 노출 순위 효과를 적용하지 않습니다 (eta=0).")
            return 0.0
        return self._check_multiplier((cfg or {}).get("eta", 0.0), "position_bias.eta")

    def position_multipliers(self, n_items: int) -> list[float]:
        """노출 목록 길이 n_items에 대한 순위별 view 확률 배수.

        (1/position)^eta를 목록 평균이 1이 되게 나눈다. 위쪽일수록 크고,
        목록 전체의 평균 클릭률은 순위 효과가 없을 때와 같게 유지된다.
        """
        if n_items <= 0:
            return []
        raw = [(1.0 / position) ** self.position_eta for position in range(1, n_items + 1)]
        mean = sum(raw) / len(raw)
        return [value / mean for value in raw]

    def _parse_transitions(self) -> dict[str, float]:
        raw = self.sim_config["transitions"]
        out: dict[str, float] = {}
        for key in ("impression_to_view", "search_to_view", "view_to_cart", "cart_to_purchase"):
            out[key] = self._check_probability(raw[key], f"transitions.{key}")
        # 사용자 선호 대분류(연령·성별 기반) 상품의 view 확률 배수
        out["like_click"] = self._check_multiplier(
            raw.get("like_click", 1.0), "transitions.like_click"
        )
        # 배치 생성기가 추천 후보에 페르소나 like_cat 상품을 섞는 확률
        raw_exposure = raw.get("like_cat_exposure")
        if raw_exposure is None:
            logger.warning(
                "transitions.like_cat_exposure가 없어 기본값 %s를 사용합니다 "
                "(transitions.like_click은 이제 선호 대분류 클릭 배수입니다).",
                DEFAULT_LIKE_CAT_EXPOSURE,
            )
            raw_exposure = DEFAULT_LIKE_CAT_EXPOSURE
        out["like_cat_exposure"] = self._check_probability(
            raw_exposure, "transitions.like_cat_exposure"
        )
        # 배치 생성기가 추천 후보에 카탈로그 전체 무작위 상품을 섞는 확률
        raw_random = raw.get("random_exposure")
        if raw_random is None:
            logger.warning(
                "transitions.random_exposure가 없어 기본값 %s를 사용합니다.",
                DEFAULT_RANDOM_EXPOSURE,
            )
            raw_random = DEFAULT_RANDOM_EXPOSURE
        out["random_exposure"] = self._check_probability(raw_random, "transitions.random_exposure")
        if out["like_cat_exposure"] + out["random_exposure"] > 1.0 + 1e-9:
            raise SimulatorConfigError(
                "transitions.like_cat_exposure + random_exposure는 1 이하여야 합니다: "
                f"{out['like_cat_exposure']} + {out['random_exposure']}"
            )
        out["search_session_ratio"] = self._check_probability(
            raw.get("search_session_ratio", 0.0) or 0.0, "transitions.search_session_ratio"
        )
        return out

    @staticmethod
    def _check_multiplier(value: Any, name: str) -> float:
        try:
            multiplier = float(value)
        except (TypeError, ValueError) as exc:
            raise SimulatorConfigError(f"{name} 값이 숫자가 아닙니다: {value!r}") from exc
        if not np.isfinite(multiplier) or multiplier < 0:
            raise SimulatorConfigError(f"{name}은(는) 0 이상이어야 합니다: {multiplier}")
        return multiplier

    @staticmethod
    def _check_probability(value: Any, name: str) -> float:
        try:
            prob = float(value)
        except (TypeError, ValueError) as exc:
            raise SimulatorConfigError(f"{name} 값이 숫자가 아닙니다: {value!r}") from exc
        if not 0.0 <= prob <= 1.0:
            raise SimulatorConfigError(f"{name}은(는) 0~1이어야 합니다: {prob}")
        return prob

    @staticmethod
    def _parse_ratio_apply(value: Any, persona: str) -> frozenset[str]:
        if value is None:
            return frozenset()
        if isinstance(value, str) and value.strip().lower() in ("none", ""):
            return frozenset()
        items = value if isinstance(value, (list, tuple, set)) else [value]
        keys: set[str] = set()
        for item in items:
            text = str(item).strip()
            if text in STAGE_RATIO_KEYS:
                keys.add(text)
                continue
            try:
                step = int(text)
            except ValueError as exc:
                raise SimulatorConfigError(
                    f"{persona}.price.ratio_apply 값을 해석할 수 없습니다: {item!r}"
                ) from exc
            if step not in PRICE_STEP_KEYS:
                raise SimulatorConfigError(
                    f"{persona}.price.ratio_apply는 1(view), 2(cart), 3(purchase)만 "
                    f"허용됩니다: {item!r}"
                )
            keys.add(PRICE_STEP_KEYS[step])
        return frozenset(keys)

    def _parse_behaviors(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for name, persona_cfg in self.sim_config["personas"].items():
            behavior = (persona_cfg or {}).get("behavior") or {}
            price = behavior.get("price") or {}
            parsed = {
                "like_cat": frozenset(str(c).strip() for c in (behavior.get("like_cat") or [])),
                "like_click": float(behavior.get("like_click", 1.0)),
                "no_like_click": float(behavior.get("no_like_click", 1.0)),
                "new_product_click": float(behavior.get("new_product_click", 1.0)),
                **{key: float(behavior.get(key, 1.0)) for key in STAGE_RATIO_KEYS},
                "price_apply": self._parse_ratio_apply(price.get("ratio_apply"), name),
                "price_like": float(price.get("like") or 0),
                "price_like_ratio": float(price.get("like_ratio", 1.0)),
                "price_hate": float(price.get("hate") or 0),
                "price_hate_ratio": float(price.get("hate_ratio", 1.0)),
            }
            for key, value in parsed.items():
                if isinstance(value, float) and (not np.isfinite(value) or value < 0):
                    raise SimulatorConfigError(
                        f"personas.{name}.behavior.{key}는 0 이상의 유한한 값이어야 합니다: {value}"
                    )
            out[name] = parsed
        return out

    def _build_like_index(self) -> tuple[dict[str, list[Product]], dict[str, frozenset[str]]]:
        """페르소나별 like_cat 상품 목록과 product_id 집합 (category_l3 기준)."""
        l3_names = {str(c).strip(): c for c in self.by_l3}
        like_products: dict[str, list[Product]] = {}
        liked_ids: dict[str, frozenset[str]] = {}
        for name, behavior in self.behaviors.items():
            like_cat = behavior["like_cat"]
            matched_products = [
                p for cat in sorted(like_cat) if cat in l3_names for p in self.by_l3[l3_names[cat]]
            ]
            unmatched = sorted(like_cat - l3_names.keys())
            if unmatched:
                logger.warning("%s.like_cat 중 카탈로그에 없는 카테고리: %s", name, unmatched)
            like_products[name] = matched_products
            liked_ids[name] = frozenset(p.product_id for p in matched_products)
        return like_products, liked_ids

    @staticmethod
    def _weighted_choice(
        rng: np.random.Generator, values: Sequence[Any], weights: Sequence[float]
    ) -> Any:
        weight_array = np.asarray(weights, dtype=float)
        if len(values) == 0 or len(values) != len(weight_array):
            raise SimulatorConfigError("가중치 선택에 사용할 값/가중치가 올바르지 않습니다.")
        if not np.isfinite(weight_array).all() or (weight_array < 0).any():
            raise SimulatorConfigError("확률 가중치는 유한한 0 이상이어야 합니다.")
        total = float(weight_array.sum())
        if total <= 0:
            raise SimulatorConfigError("확률 가중치 합계는 0보다 커야 합니다.")
        return values[int(rng.choice(len(values), p=weight_array / total))]

    def sim_end(self) -> datetime:
        """date.sim_date를 tz-aware datetime으로 반환한다."""
        sim_date = self.sim_config.get("date", {}).get("sim_date")
        if sim_date:
            return to_aware_datetime(sim_date, self.timezone)
        return datetime(2020, 9, 22, tzinfo=self.timezone)

    def _create_users(self) -> None:
        customer = self.sim_config["customer"]
        age_dist = customer["age_group_distribution"]
        gender_dist = customer.get("gender_distribution", {"F": 0.5, "M": 0.5})
        personas = self.sim_config["personas"]
        persona_names = list(personas)
        persona_weights = [float(personas[name]["ratio"]) for name in persona_names]
        age_names = list(age_dist)
        gender_names = list(gender_dist)
        n_users = int(self.sim_config["scale"]["n_users"])

        sim_now = self.sim_end()
        start_date = datetime(2018, 9, 20, tzinfo=self.timezone)
        # 가입일은 sim_end 1~max_days일 전. 0일(=sim_end 당일 0시)이면 활동할 시간이
        # 없어 이벤트 없는 사용자가 생기므로 제외한다.
        max_days = max(1, (sim_now - start_date).days)

        for index in range(n_users):
            user_id = f"U{index}"
            age_group = self._weighted_choice(
                self.rng, age_names, [float(age_dist[x]) for x in age_names]
            )
            gender = self._weighted_choice(
                self.rng, gender_names, [float(gender_dist[x]) for x in gender_names]
            )
            persona_name = self._weighted_choice(self.rng, persona_names, persona_weights)
            signup_at = sim_now - timedelta(days=int(self.rng.integers(1, max_days + 1)))
            persona = Persona(persona_name)
            user = User(
                user_id=user_id,
                age_group=age_group,
                gender=gender,
                signup_at=signup_at,
                persona=persona,
            )
            self._users[user_id] = user
            self._preferences[user_id] = self._make_preferences(age_group, gender)

    def _make_preferences(self, age_group: str, gender: str) -> dict[str, Any]:
        customer = self.sim_config["customer"]
        raw_weights = customer["age_category_weights"].get(age_group)
        if raw_weights is None:
            raise SimulatorConfigError(f"age_category_weights에 {age_group}가 없습니다.")
        mapping = customer["category_l1_mapping"]
        category_weights: dict[str, float] = {}
        for key, raw_weight in raw_weights.items():
            target = mapping[key]
            category = target.get(gender) if isinstance(target, dict) else target
            weight = float(raw_weight)
            if weight > 0 and category in self.by_l1:
                category_weights[str(category)] = category_weights.get(str(category), 0.0) + weight

        if not category_weights:
            available = sorted(self.by_l1)
            if not available:
                raise SimulatorConfigError("상품 카탈로그에 category_l1이 없습니다.")
            category_weights = {category: 1.0 for category in available}

        l1_values = list(category_weights)
        preferred_l1 = self._weighted_choice(self.rng, l1_values, list(category_weights.values()))
        l3_values = sorted({p.category_l3 for p in self.by_l1[preferred_l1]})
        count_cfg = customer["preferred_category_count"]
        low = int(count_cfg["min"])
        high = int(count_cfg["max"])
        if low < 0 or high < low:
            raise SimulatorConfigError("preferred_category_count 범위가 잘못되었습니다.")
        n = min(len(l3_values), int(self.rng.integers(low, high + 1)))
        chosen = self.rng.choice(l3_values, size=n, replace=False).tolist() if n else []
        return {"category_l1": preferred_l1, "category_l3": frozenset(chosen)}

    # ------------------------------------------------------------- public api
    @property
    def users(self) -> list[User]:
        """Generated User rows in deterministic user_id order."""
        return list(self._users.values())

    def user(self, user_id: str) -> User:
        try:
            return self._users[user_id]
        except KeyError as exc:
            raise KeyError(f"시뮬레이터에 등록되지 않은 사용자입니다: {user_id}") from exc

    def preferences(self, user_id: str) -> dict[str, Any]:
        """사용자의 선호 category_l1 / category_l3 (읽기 전용 복사본)."""
        self.user(user_id)
        pref = self._preferences[user_id]
        return {"category_l1": pref["category_l1"], "category_l3": frozenset(pref["category_l3"])}

    def max_response_span(self, n_items: int) -> timedelta:
        """respond()/respond_to_search()가 now 이후로 만들 수 있는 최대 시간 폭."""
        # 상품마다 view/cart/purchase 최대 3개, 각 간격 최대 reaction_max_interval초
        return timedelta(seconds=3 * max(0, int(n_items)) * self.reaction_max_interval)

    # ------------------------------------------------------------- internals
    def _live_id(self, letter: str, counter: int) -> str:
        if counter > LIVE_COUNTER_MAX:
            raise RuntimeError(
                f"live {letter} ID 순번이 한 실행의 한도({LIVE_COUNTER_MAX:,})를 넘었습니다. "
                "시뮬레이터를 다시 생성하세요."
            )
        return f"{letter}{self._live_prefix}{counter:0{LIVE_COUNTER_DIGITS}d}"

    def _next_event_id(self) -> str:
        self._event_counter += 1
        if self.id_namespace == "live":
            return self._live_id("E", self._event_counter)
        return f"E{self._event_counter:010d}"

    def _next_session_id(self) -> str:
        self._session_counter += 1
        if self.id_namespace == "live":
            return self._live_id("S", self._session_counter)
        return f"S{self._session_counter:06d}"

    def _session_for(self, user_id: str, now: datetime) -> str:
        previous = self._last_session.get(user_id)
        if previous is not None:
            session_id, last_seen = previous
            if timedelta(0) <= now - last_seen <= self.session_timeout:
                self._last_session[user_id] = (session_id, now)
                return session_id
        session_id = self._next_session_id()
        self._last_session[user_id] = (session_id, now)
        return session_id

    def _make_event(
        self,
        user_id: str,
        session_id: str,
        event_type: EventType,
        now: datetime,
        *,
        product_id: str | None = None,
        query: str | None = None,
        position: int | None = None,
    ) -> Event:
        return Event(
            event_id=self._next_event_id(),
            user_id=user_id,
            session_id=session_id,
            event_type=event_type,
            product_id=product_id,
            query=query,
            position=position,
            timestamp=now,
        )

    @staticmethod
    def _clamp_probability(base: float, *multipliers: float) -> float:
        probability = float(base)
        for multiplier in multipliers:
            probability *= float(multiplier)
        return min(1.0, max(0.0, probability))

    @staticmethod
    def _price_multipliers(behavior: dict[str, Any], price: Any) -> dict[str, float]:
        """단계 키(iv_ratio/vc_ratio/cp_ratio) -> 가격 배수."""
        if not behavior["price_apply"] or price is None:
            return {}
        try:
            value = float(price)
        except (TypeError, ValueError):
            return {}
        if not np.isfinite(value):
            return {}
        multiplier = 1.0
        if behavior["price_like"] > 0 and value <= behavior["price_like"]:
            multiplier *= behavior["price_like_ratio"]
        if behavior["price_hate"] > 0 and value >= behavior["price_hate"]:
            multiplier *= behavior["price_hate_ratio"]
        return {key: multiplier for key in behavior["price_apply"]}

    def _registered_at(self, product: Product) -> datetime | None:
        value = getattr(product, "registered_at", None)
        if value is None:
            return None
        return to_aware_datetime(value, self.timezone)

    def _check_request(self, user_id: str, now: datetime) -> tuple[User, datetime]:
        if user_id not in self._users:
            raise KeyError(f"시뮬레이터에 등록되지 않은 사용자입니다: {user_id}")
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now는 timezone-aware datetime이어야 합니다.")
        return self._users[user_id], now.astimezone(self.timezone)

    def _check_product_ids(self, product_ids: Sequence[str], now: datetime) -> list[str]:
        ids = [str(product_id) for product_id in product_ids]
        unknown = sorted(set(ids) - self.product_by_id.keys())
        if unknown:
            raise ValueError(f"추천 목록에 카탈로그에 없는 product_id가 있습니다: {unknown[:5]}")
        if len(set(ids)) != len(ids):
            dup = sorted(i for i, count in Counter(ids).items() if count > 1)
            raise ValueError(f"추천 목록에 중복 product_id가 있습니다: {dup[:5]}")
        future = [
            i
            for i in ids
            if (reg := self._registered_at(self.product_by_id[i])) is not None and reg > now
        ]
        if future:
            raise ValueError(f"now 이후에 등록된 상품이 추천되었습니다: {future[:5]}")
        return ids

    def _reactions(
        self,
        user: User,
        session_id: str,
        product_ids: Sequence[str],
        now: datetime,
        *,
        entry: str,
    ) -> list[Event]:
        """entry='impression' 또는 'search' 경로로 view/cart/purchase를 시뮬레이션.

        impression 경로에서는 product_ids 순서가 노출 순위(position 1부터)이며,
        순위 배수(position_multipliers)를 view 확률에 곱한다. search 결과에는 순위가 없다.
        schemas.Event 규칙: view/cart/purchase는 product_id만 갖고 query·position은 None.
        """
        persona = user.persona.value
        behavior = self.behaviors[persona]
        liked_ids = self._liked_ids[persona]
        preferred_l1 = self._preferences[user.user_id]["category_l1"]
        preferred_l1_multiplier = self.transitions["like_click"]
        if entry == "search":
            base_view = self.transitions["search_to_view"]
            entry_ratio = behavior["sv_ratio"]
            position_factors = [1.0] * len(product_ids)
        else:
            base_view = self.transitions["impression_to_view"]
            entry_ratio = behavior["iv_ratio"]
            position_factors = self.position_multipliers(len(product_ids))

        events: list[Event] = []
        cursor = now

        def advance() -> datetime:
            nonlocal cursor
            cursor = cursor + timedelta(
                seconds=int(self.rng.integers(1, self.reaction_max_interval + 1))
            )
            return cursor

        for product_id, position_factor in zip(product_ids, position_factors, strict=True):
            product = self.product_by_id[product_id]
            # 페르소나가 좋아하는 소분류(like_cat) -> like_click, 그 외 -> no_like_click
            liked = product_id in liked_ids
            like_multiplier = behavior["like_click" if liked else "no_like_click"]
            # 사용자 선호 대분류(연령·성별 기반, 선호 소분류 포함) -> transitions.like_click
            l1_multiplier = preferred_l1_multiplier if product.category_l1 == preferred_l1 else 1.0
            registered_at = self._registered_at(product)
            is_new = (
                registered_at is not None
                and timedelta(0) <= now - registered_at <= self.new_item_window
            )
            new_multiplier = behavior["new_product_click"] if is_new else 1.0
            price_multipliers = self._price_multipliers(behavior, getattr(product, "price", None))

            p_view = self._clamp_probability(
                base_view,
                entry_ratio,
                like_multiplier,
                l1_multiplier,
                new_multiplier,
                price_multipliers.get("iv_ratio", 1.0),
                position_factor,
            )
            if self.rng.random() >= p_view:
                continue
            events.append(
                self._make_event(
                    user.user_id,
                    session_id,
                    EventType.VIEW,
                    advance(),
                    product_id=product_id,
                )
            )

            p_cart = self._clamp_probability(
                self.transitions["view_to_cart"],
                behavior["vc_ratio"],
                price_multipliers.get("vc_ratio", 1.0),
            )
            if self.rng.random() >= p_cart:
                continue
            events.append(
                self._make_event(
                    user.user_id, session_id, EventType.CART, advance(), product_id=product_id
                )
            )

            p_purchase = self._clamp_probability(
                self.transitions["cart_to_purchase"],
                behavior["cp_ratio"],
                price_multipliers.get("cp_ratio", 1.0),
            )
            if self.rng.random() < p_purchase:
                events.append(
                    self._make_event(
                        user.user_id,
                        session_id,
                        EventType.PURCHASE,
                        advance(),
                        product_id=product_id,
                    )
                )
        return events

    def respond(
        self,
        user_id: str,
        recommended_ids: Sequence[str],
        now: datetime,
    ) -> list[Event]:
        """Return impressions first, followed by persona-driven funnel events.

        Impressions are stamped at ``now``; reactions follow at increasing times
        within ``max_response_span(len(recommended_ids))`` after ``now``.
        """
        user, now = self._check_request(user_id, now)
        ids = self._check_product_ids(recommended_ids, now)
        session_id = self._session_for(user_id, now)

        events: list[Event] = []
        # Contract: all impressions appear first and preserve recommender order.
        for position, product_id in enumerate(ids, start=1):
            events.append(
                self._make_event(
                    user_id,
                    session_id,
                    EventType.IMPRESSION,
                    now,
                    product_id=product_id,
                    position=position,
                )
            )
        events.extend(self._reactions(user, session_id, ids, now, entry="impression"))
        return events

    def respond_to_search(
        self,
        user_id: str,
        query: str,
        result_ids: Sequence[str],
        now: datetime,
        *,
        new_session: bool = False,
    ) -> list[Event]:
        """SEARCH 이벤트 1건과 검색 결과에 대한 view/cart/purchase 반응을 반환한다.

        search->view에는 transitions.search_to_view와 behavior.sv_ratio를 쓴다.
        """
        user, now = self._check_request(user_id, now)
        ids = self._check_product_ids(result_ids, now)
        session_id = self._next_session_id() if new_session else self._session_for(user_id, now)
        if new_session:
            self._last_session[user_id] = (session_id, now)
        events = [self._make_event(user_id, session_id, EventType.SEARCH, now, query=query)]
        events.extend(self._reactions(user, session_id, ids, now, entry="search"))
        return events

    def generate_search_event(
        self,
        user_id: str,
        now: datetime,
        *,
        new_session: bool = False,
    ) -> Event:
        """Generate a search event.

        ``new_session=True`` is intended for offline batch generation where
        each generated search represents an independent session. The default
        preserves the normal timeout-based session reuse used by existing
        callers and does not change ``respond()`` behavior.
        """
        _, now = self._check_request(user_id, now)
        session_id = self._next_session_id() if new_session else self._session_for(user_id, now)
        categories = sorted(self._preferences[user_id]["category_l3"])
        query = str(self.rng.choice(categories)) if categories else "패션"
        return self._make_event(user_id, session_id, EventType.SEARCH, now, query=query)
