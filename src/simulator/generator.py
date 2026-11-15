"""Synthetic user simulator implementing ``contracts.simulator.UserSimulator``.

The simulator owns generated User rows, private preference profiles, session state,
and deterministic Event IDs. Product/User/Event field definitions remain owned by
``src.contracts.schemas``.

반응 모델 (로지스틱): 각 단계의 확률 = sigmoid(점수), 점수 = 기본 로짓 + 효과 점수의 합.
곱한 뒤 1에서 자르는 단계가 없어 어떤 값을 넣어도 0~1 안이고, 한 효과가 다른 효과를 지우지 않는다.
점수 +0.7 ≈ 오즈 2배, -0.7 ≈ 오즈 1/2배.

    view     z = logit(transitions.impression_to_view | search_to_view)
                 + like_cat_score·[페르소나 like_cat] + response_model.user_pref_l1·[선호 대분류]
                 + response_model.user_pref_l3·[선호 소분류] + new_product_score·[신상품]
                 + view_score + price.view - response_model.position_eta·ln(position)
                 (position 항은 impression 경로만)
    cart     z = logit(transitions.view_to_cart) + cart_score + pref_l3_score.cart·[선호 소분류]
                 + price.cart
                 + response_model.cart_like_bonus·([페르소나 like_cat] + [선호 소분류])
    purchase z = logit(transitions.cart_to_purchase) + purchase_score
                 + pref_l3_score.purchase·[선호 소분류] + price.purchase

사용자 선호 항(response_model.*)은 모든 페르소나에 같고, 페르소나는 behavior의 자기 항만 바꾼다.
behavior.pref_l3_score는 "사용자 선호 소분류에 유독 강하게 반응하는" 페르소나(brand_loyal 등)를
위한 추가 항이며, 공통 항에 더해진다. behavior.preferred_category_count로 그 페르소나의 선호
소분류 개수를 customer 설정과 다르게 정할 수 있다.
선호 대분류/소분류는 연령·성별로 정한 사용자 선호(_make_preferences)이다.
price: price <= price.cheap_max 이면 cheap 점수, price >= price.expensive_min 이면 expensive 점수
       (0이면 그 조건 미사용).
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
from src.common.seed import derive_seed, make_rng
from src.contracts.schemas import Event, EventType, Persona, Product, User
from src.simulator.catalog import load_catalog, preferences_fingerprint

logger = logging.getLogger(__name__)
KST = ZoneInfo("Asia/Seoul")

# 반응 이벤트(view/cart/purchase) 사이 최대 간격 기본값(초)
DEFAULT_REACTION_MAX_INTERVAL_SECONDS = 30
REACTION_STAGES = ("view", "cart", "purchase")
# 곱셈 방식에서 쓰던 behavior 키. 남아 있으면 조용히 무시하지 않고 설정 오류로 알린다.
LEGACY_BEHAVIOR_KEYS = (
    "like_click",
    "no_like_click",
    "new_product_click",
    "iv_ratio",
    "sv_ratio",
    "vc_ratio",
    "cp_ratio",
)
LEGACY_PRICE_KEYS = ("ratio_apply", "like", "like_ratio", "hate", "hate_ratio")
# 로짓 계산 시 확률을 이 범위로 제한 (0/1이면 로짓이 무한대)
PROBABILITY_EPS = 1e-6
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
        self._base_seed = int(self.config["seed"])
        # 사용자 생성 전용. 반응(respond 등)은 요청마다 _request_rng()으로 따로 만든다.
        self.rng = make_rng("simulator", self._base_seed)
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
        self.response_model = self._parse_response_model()
        self.position_eta = self.response_model["position_eta"]
        # 각 단계 점수의 시작값 (모든 효과가 0일 때의 확률 = transitions 값)
        self.base_logits = {
            "impression_view": self._logit(self.transitions["impression_to_view"]),
            "search_view": self._logit(self.transitions["search_to_view"]),
            "cart": self._logit(self.transitions["view_to_cart"]),
            "purchase": self._logit(self.transitions["cart_to_purchase"]),
        }
        self.behaviors = self._parse_behaviors()
        self.like_products, self._liked_ids = self._build_like_index()
        self._create_users()

    # ------------------------------------------------------------------ setup
    def _load_products(self) -> list[Product]:
        """paths.products를 배치와 같은 규칙(load_catalog)으로 읽는다.

        sim_end 이후 등록 상품을 빼지 않으면 카탈로그의 분류 구성이 배치와 달라져,
        같은 시드라도 사용자 선호가 달라진다.
        """
        return load_catalog(get_path("products", self.config), self.sim_end(), self.timezone)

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

    def _parse_response_model(self) -> dict[str, float]:
        """response_model: 모든 페르소나에 공통인 사용자 선호·순위 점수."""
        if "position_bias" in self.sim_config:
            raise SimulatorConfigError(
                "position_bias는 더 이상 쓰지 않습니다. response_model.position_eta로 옮기세요."
            )
        cfg = self.sim_config.get("response_model")
        if not isinstance(cfg, dict):
            raise SimulatorConfigError(
                "response_model 설정이 필요합니다 "
                "(user_pref_l1, user_pref_l3, cart_like_bonus, position_eta)."
            )
        out = {
            "user_pref_l1": self._check_score(
                cfg.get("user_pref_l1", 0.0), "response_model.user_pref_l1"
            ),
            "user_pref_l3": self._check_score(
                cfg.get("user_pref_l3", 0.0), "response_model.user_pref_l3"
            ),
            "cart_like_bonus": self._check_score(
                cfg.get("cart_like_bonus", 0.0), "response_model.cart_like_bonus"
            ),
            "position_eta": self._check_score(
                cfg.get("position_eta", 0.0), "response_model.position_eta"
            ),
        }
        if out["position_eta"] < 0:
            raise SimulatorConfigError("response_model.position_eta는 0 이상이어야 합니다.")
        return out

    def position_scores(self, n_items: int) -> list[float]:
        """노출 순위별 view 점수 보정: -position_eta·ln(position). 1위는 0."""
        return [-self.position_eta * float(np.log(position)) for position in range(1, n_items + 1)]

    def _parse_transitions(self) -> dict[str, float]:
        raw = self.sim_config["transitions"]
        out: dict[str, float] = {}
        for key in ("impression_to_view", "search_to_view", "view_to_cart", "cart_to_purchase"):
            out[key] = self._check_probability(raw[key], f"transitions.{key}")
        if "like_click" in raw:
            raise SimulatorConfigError(
                "transitions.like_click은 더 이상 쓰지 않습니다 "
                "(페르소나 behavior.like_click과 이름이 겹쳐 혼동). "
                "사용자 선호 대분류 효과는 response_model.user_pref_l1로 옮기세요."
            )
        # 배치 생성기가 추천 후보에 페르소나 like_cat 상품을 섞는 확률
        raw_exposure = raw.get("like_cat_exposure")
        if raw_exposure is None:
            logger.warning(
                "transitions.like_cat_exposure가 없어 기본값 %s를 사용합니다.",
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
    def _check_score(value: Any, name: str) -> float:
        """로지스틱 점수 항: 유한한 실수 (음수 허용)."""
        try:
            score = float(value)
        except (TypeError, ValueError) as exc:
            raise SimulatorConfigError(f"{name} 값이 숫자가 아닙니다: {value!r}") from exc
        if not np.isfinite(score):
            raise SimulatorConfigError(f"{name}은(는) 유한한 값이어야 합니다: {score}")
        return score

    @staticmethod
    def _logit(probability: float) -> float:
        p = min(1.0 - PROBABILITY_EPS, max(PROBABILITY_EPS, float(probability)))
        return float(np.log(p / (1.0 - p)))

    @staticmethod
    def _sigmoid(score: float) -> float:
        # 큰 음수에서 exp 오버플로를 피하는 형태
        if score >= 0:
            return 1.0 / (1.0 + float(np.exp(-score)))
        e = float(np.exp(score))
        return e / (1.0 + e)

    @staticmethod
    def _check_probability(value: Any, name: str) -> float:
        try:
            prob = float(value)
        except (TypeError, ValueError) as exc:
            raise SimulatorConfigError(f"{name} 값이 숫자가 아닙니다: {value!r}") from exc
        if not 0.0 <= prob <= 1.0:
            raise SimulatorConfigError(f"{name}은(는) 0~1이어야 합니다: {prob}")
        return prob

    def _parse_behaviors(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for name, persona_cfg in self.sim_config["personas"].items():
            behavior = (persona_cfg or {}).get("behavior") or {}
            price = behavior.get("price") or {}
            legacy = [k for k in LEGACY_BEHAVIOR_KEYS if k in behavior]
            legacy += [f"price.{k}" for k in LEGACY_PRICE_KEYS if k in price]
            if legacy:
                raise SimulatorConfigError(
                    f"personas.{name}.behavior에 곱셈 방식 키가 남아 있습니다: {legacy}. "
                    "로지스틱 점수 키(like_cat_score, new_product_score, view_score, "
                    "cart_score, purchase_score, price.cheap_max/expensive_min/view/cart/purchase)"
                    "로 바꾸세요."
                )
            prefix = f"personas.{name}.behavior"
            parsed: dict[str, Any] = {
                "like_cat": frozenset(str(c).strip() for c in (behavior.get("like_cat") or [])),
                "like_cat_score": self._check_score(
                    behavior.get("like_cat_score", 0.0), f"{prefix}.like_cat_score"
                ),
                "new_product_score": self._check_score(
                    behavior.get("new_product_score", 0.0), f"{prefix}.new_product_score"
                ),
            }
            for stage in REACTION_STAGES:
                parsed[f"{stage}_score"] = self._check_score(
                    behavior.get(f"{stage}_score", 0.0), f"{prefix}.{stage}_score"
                )
            # 사용자 선호 소분류 상품에만 더하는 페르소나 점수 (예: brand_loyal)
            pref_l3_cfg = behavior.get("pref_l3_score") or {}
            if not isinstance(pref_l3_cfg, dict):
                raise SimulatorConfigError(
                    f"{prefix}.pref_l3_score는 {{view, cart, purchase}} 형태여야 합니다."
                )
            for stage in REACTION_STAGES:
                parsed[f"pref_l3_{stage}"] = self._check_score(
                    pref_l3_cfg.get(stage, 0.0), f"{prefix}.pref_l3_score.{stage}"
                )
            parsed["preferred_category_count"] = self._parse_count_override(
                behavior.get("preferred_category_count"), f"{prefix}.preferred_category_count"
            )
            cheap_max = self._check_score(
                price.get("cheap_max", 0) or 0, f"{prefix}.price.cheap_max"
            )
            expensive_min = self._check_score(
                price.get("expensive_min", 0) or 0, f"{prefix}.price.expensive_min"
            )
            if cheap_max < 0 or expensive_min < 0:
                raise SimulatorConfigError(f"{prefix}.price의 기준 가격은 0 이상이어야 합니다.")
            if cheap_max > 0 and expensive_min > 0 and cheap_max >= expensive_min:
                raise SimulatorConfigError(
                    f"{prefix}.price.cheap_max({cheap_max})는 expensive_min({expensive_min})보다 "
                    "작아야 합니다."
                )
            parsed["price_cheap_max"] = cheap_max
            parsed["price_expensive_min"] = expensive_min
            for stage in REACTION_STAGES:
                stage_cfg = price.get(stage) or {}
                if not isinstance(stage_cfg, dict):
                    raise SimulatorConfigError(
                        f"{prefix}.price.{stage}는 "
                        "{cheap: 점수, expensive: 점수} 형태여야 합니다."
                    )
                for level in ("cheap", "expensive"):
                    parsed[f"price_{stage}_{level}"] = self._check_score(
                        stage_cfg.get(level, 0.0), f"{prefix}.price.{stage}.{level}"
                    )
            out[name] = parsed
        return out

    @staticmethod
    def _parse_count_override(value: Any, name: str) -> tuple[int, int] | None:
        """페르소나별 선호 소분류 개수 {min, max}. 없으면 customer 설정을 쓴다."""
        if value is None:
            return None
        if not isinstance(value, dict) or "min" not in value or "max" not in value:
            raise SimulatorConfigError(f"{name}는 {{min, max}} 형태여야 합니다.")
        low, high = int(value["min"]), int(value["max"])
        if low < 0 or high < low:
            raise SimulatorConfigError(f"{name} 범위가 잘못되었습니다: {low}~{high}")
        return low, high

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
            self._preferences[user_id] = self._make_preferences(age_group, gender, persona_name)

    def _make_preferences(
        self, age_group: str, gender: str, persona: str | None = None
    ) -> dict[str, Any]:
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
        override = self.behaviors[persona]["preferred_category_count"] if persona else None
        if override is not None:
            low, high = override
        else:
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

    def preferences_fingerprint(self, n_users: int | None = None) -> str:
        """사용자 선호(대분류·소분류)의 지문. 배치와 A/B 시뮬레이터가 같은지 비교할 때 쓴다.

        n_users를 주면 앞에서부터 그 수만큼의 사용자만 쓴다. 사용자는 순서대로 만들어지므로
        사용자 수가 다른 두 시뮬레이터도 앞부분은 같아야 한다.
        """
        user_ids = list(self._preferences)
        if n_users is not None:
            user_ids = user_ids[:n_users]
        return preferences_fingerprint({uid: self._preferences[uid] for uid in user_ids})

    def max_response_span(self, n_items: int) -> timedelta:
        """respond()/respond_to_search()가 now 이후로 만들 수 있는 최대 시간 폭."""
        # 상품마다 view/cart/purchase 최대 3개, 각 간격 최대 reaction_max_interval초
        return timedelta(seconds=3 * max(0, int(n_items)) * self.reaction_max_interval)

    # ------------------------------------------------------------- internals
    def _request_rng(
        self, kind: str, user_id: str, now: datetime, items: Sequence[str] = (), extra: str = ""
    ) -> np.random.Generator:
        """요청 하나의 반응에 쓰는 난수 생성기.

        (시드, 요청 종류, user_id, now, 상품 목록, 검색어)만으로 정해진다. 호출 이력(앞선 호출,
        다른 사용자의 호출, 호출 순서)과 무관하므로 "같은 시드·같은 입력이면 같은 반응"이 성립하고,
        A/B에서 두 군이 같은 목록을 받으면 같은 반응을 얻는다 (contracts/simulator.py).
        event_id·session_id는 호출 순번으로 매기므로 호출 이력에 따라 달라질 수 있다.
        """
        key = "|".join([kind, user_id, now.isoformat(), extra, ",".join(items)])
        return np.random.default_rng(derive_seed(f"simulator-request:{key}", self._base_seed))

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
    def _price_scores(behavior: dict[str, Any], price: Any) -> dict[str, float]:
        """단계(view/cart/purchase)별 가격 점수. 가격이 없으면 모두 0."""
        scores = dict.fromkeys(REACTION_STAGES, 0.0)
        if price is None:
            return scores
        try:
            value = float(price)
        except (TypeError, ValueError):
            return scores
        if not np.isfinite(value):
            return scores
        cheap = behavior["price_cheap_max"] > 0 and value <= behavior["price_cheap_max"]
        expensive = behavior["price_expensive_min"] > 0 and value >= behavior["price_expensive_min"]
        for stage in REACTION_STAGES:
            if cheap:
                scores[stage] += behavior[f"price_{stage}_cheap"]
            if expensive:
                scores[stage] += behavior[f"price_{stage}_expensive"]
        return scores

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
        rng: np.random.Generator,
        *,
        entry: str,
    ) -> list[Event]:
        """entry='impression' 또는 'search' 경로로 view/cart/purchase를 시뮬레이션.

        각 단계 확률 = sigmoid(점수) (모듈 docstring 참고).
        impression 경로에서는 product_ids 순서가 노출 순위(position 1부터)이며 순위 점수를 더한다.
        search 결과에는 순위가 없다.
        schemas.Event 규칙: view/cart/purchase는 product_id만 갖고 query·position은 None.
        """
        persona = user.persona.value
        behavior = self.behaviors[persona]
        liked_ids = self._liked_ids[persona]
        preference = self._preferences[user.user_id]
        preferred_l1 = preference["category_l1"]
        preferred_l3 = preference["category_l3"]
        rm = self.response_model
        if entry == "search":
            base_view = self.base_logits["search_view"]
            position_terms = [0.0] * len(product_ids)
        else:
            base_view = self.base_logits["impression_view"]
            position_terms = self.position_scores(len(product_ids))

        events: list[Event] = []
        cursor = now

        def advance() -> datetime:
            nonlocal cursor
            cursor = cursor + timedelta(
                seconds=int(rng.integers(1, self.reaction_max_interval + 1))
            )
            return cursor

        for product_id, position_term in zip(product_ids, position_terms, strict=True):
            product = self.product_by_id[product_id]
            liked = 1.0 if product_id in liked_ids else 0.0
            pref_l1 = 1.0 if product.category_l1 == preferred_l1 else 0.0
            pref_l3 = 1.0 if product.category_l3 in preferred_l3 else 0.0
            registered_at = self._registered_at(product)
            is_new = (
                1.0
                if registered_at is not None
                and timedelta(0) <= now - registered_at <= self.new_item_window
                else 0.0
            )
            price_scores = self._price_scores(behavior, getattr(product, "price", None))

            z_view = (
                base_view
                + behavior["like_cat_score"] * liked
                + rm["user_pref_l1"] * pref_l1
                + rm["user_pref_l3"] * pref_l3
                + behavior["new_product_score"] * is_new
                + behavior["view_score"]
                + behavior["pref_l3_view"] * pref_l3
                + price_scores["view"]
                + position_term
            )
            if rng.random() >= self._sigmoid(z_view):
                continue
            events.append(
                self._make_event(
                    user.user_id, session_id, EventType.VIEW, advance(), product_id=product_id
                )
            )

            z_cart = (
                self.base_logits["cart"]
                + behavior["cart_score"]
                + behavior["pref_l3_cart"] * pref_l3
                + price_scores["cart"]
                + rm["cart_like_bonus"] * (liked + pref_l3)
            )
            if rng.random() >= self._sigmoid(z_cart):
                continue
            events.append(
                self._make_event(
                    user.user_id, session_id, EventType.CART, advance(), product_id=product_id
                )
            )

            z_purchase = (
                self.base_logits["purchase"]
                + behavior["purchase_score"]
                + behavior["pref_l3_purchase"] * pref_l3
                + price_scores["purchase"]
            )
            if rng.random() < self._sigmoid(z_purchase):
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
        rng = self._request_rng("respond", user_id, now, ids)
        events.extend(self._reactions(user, session_id, ids, now, rng, entry="impression"))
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

        search->view에는 transitions.search_to_view를 기본값으로 쓴다.
        """
        user, now = self._check_request(user_id, now)
        ids = self._check_product_ids(result_ids, now)
        session_id = self._next_session_id() if new_session else self._session_for(user_id, now)
        if new_session:
            self._last_session[user_id] = (session_id, now)
        events = [self._make_event(user_id, session_id, EventType.SEARCH, now, query=query)]
        rng = self._request_rng("search", user_id, now, ids, extra=query)
        events.extend(self._reactions(user, session_id, ids, now, rng, entry="search"))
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
        rng = self._request_rng("search_query", user_id, now)
        query = str(rng.choice(categories)) if categories else "패션"
        return self._make_event(user_id, session_id, EventType.SEARCH, now, query=query)
