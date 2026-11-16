"""Torch-free generator composites shared by evaluation and FAISS processes."""

from datetime import datetime

from src.contracts.recommendation import Candidate, CandidateGenerator, SessionState
from src.recommendation.candidate.evaluate import data_cutoff


class FallbackGenerator:
    """Primary generator, or the fallback when primary returns [] (evaluation composite
    mirroring the pipeline's cold-start path; not a contract change)."""

    def __init__(self, primary: CandidateGenerator, fallback: CandidateGenerator) -> None:
        self.primary, self.fallback = primary, fallback
        self.data_cutoff: datetime = max(data_cutoff(primary), data_cutoff(fallback))

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        return self.primary.generate(user_id, n, session) or self.fallback.generate(
            user_id, n, session
        )
