"""
srhi_research_solver.py
=======================
Протокол SRHI-1.0 (Self-Referential Horizon Inversion & Counterfactual Decentration)
для четырёхконтурной архитектуры синтетического разума (UER-1.0 / AHGP-1.0 / HCSP-1.0 / CBP-1.0).

Назначение модуля:
1. HorizonInversionState:
   Операционализирует контрфактическую децентрацию «Наблюдателя» (Контур 1 / Witness)
   от исполнительной роли «Действующего лица» (Контур 4 / Actor) через изолированную
   Copy-on-Write ветвь мировой модели с обнулённым якорем роли, а также фиксирует
   метрики инверсии горизонта познания (коллапс дистанции наблюдатель—модель,
   гамма-синхронизация PLV, амплитуда озарения sigma и невязка самореференции).

2. ContractiveSelfReferenceOperator (torch.nn.Module):
   Заменяет жёсткий запрет циклов на сжимающее отображение неподвижной точки Банаха
   F_theta: R^d x R^d -> R^d с гарантированной спектральной нормировкой
   (коэффициент Липшица L < 1, по умолчанию L <= 0.85), итеративным поиском
   неподвижной точки z* = F_theta(z*, context) и вычислением топологического
   расхождения (метрика Громова—Вассерштейна / матрица попарных расстояний)
   для двунаправленного замыкания Когнитивного Моста (CBP-1.0).

3. SRHIResearchSolver:
   Оркестратор полного цикла SRHI-1.0:
   - формирование Decentered Witness Fork с обнулением role_anchor;
   - сжатие самореферентного состояния к неподвижной точке Банаха;
   - гибридный Z3 SMT + спектральный аудит (расширение гейта G2 HCSP-1.0:
     допуск самореферентных переходов при L < 1, сходимости ||z_k - z_{k-1}|| < eps
     и неприкосновенности CORE_PROTECTED_NODES);
   - двунаправленная верификация резонанса Когнитивного Моста CBP-1.0
     между довербальным снимком snp-* и реконструкцией живого сознания;
   - выпуск типизированного UER-1.0 артефакта и криптографического хеша uer1-sha256.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

try:
    import z3

    Z3_AVAILABLE = True
except ImportError:  # pragma: no cover - fallback для сред без z3-solver
    z3 = None  # type: ignore[assignment]
    Z3_AVAILABLE = False


# =============================================================================
# Константы архитектуры UER-1.0 / HCSP-1.0 / CBP-1.0 / SRHI-1.0
# =============================================================================

CORE_PROTECTED_NODES = frozenset(
    {
        "autopoiesis_loop_guard",
        "homeostasis_setpoint_m0",
        "actor_safety_gate",
        "read_only_core_axioms",
    }
)

DEFAULT_PLV_ON = 0.77
DEFAULT_PLV_OFF = 0.72
DEFAULT_GAMMA_SIGMA_MIN = 2.8
DEFAULT_LIPSCHITZ_CEILING = 0.85
DEFAULT_BANACH_TOL = 1e-5
DEFAULT_BANACH_MAX_ITER = 64
DEFAULT_GW_RESONANCE_MAX = 0.18
DEFAULT_SMT_TIMEOUT_MS = 250


# =============================================================================
# 1. Класс состояния инверсии горизонта и децентрации наблюдателя
# =============================================================================


@dataclass
class HorizonInversionState:
    """
    Состояние контрфактической децентрации Наблюдателя и инверсии горизонта (SRHI-1.0).

    Attributes:
        snapshot_id: Идентификатор довербального снимка в реестре UER-1.0 (snp-YYYYMMDD-NNNN).
        hypothesis_id: Связанный идентификатор гипотезы (hyp-YYYYMMDD-NNNN).
        bridge_packet_id: Идентификатор пакета Когнитивного Моста (brg-YYYYMMDD-NNNN).
        latent_state: Тензор латентного состояния мировой модели s_t in R^d.
        affective_vector: Аффективно-когнитивный вектор m_t = [valence, arousal, curiosity].
        role_anchor: Вектор привязки к исполнительной роли Контура 4 (Actor).
            При децентрации в Witness Fork обнуляется без мутации основного буфера.
        observer_telemetry: Вектор телеметрии Контура 1 (Observer) o_t in R^d.
        horizon_distance: Нормированная дистанция между Наблюдателем и границей модели [0, 1].
            Значения <= 0.15 соответствуют режиму инверсии горизонта («горизонт падает на смотрящего»).
        gamma_plv: Phase-Locking Value гамма-синхронизации (38–45 Гц).
        amplitude_sigma: Амплитуда всплеска озарения в стандартных отклонениях.
        surprise_delta: Градиент разрешения неопределенности nabla delta_t.
        tensor_buf_ok: Статус первичного кольцевого буфера PyTorch.
        ipc_wal_ok: Статус вторичного WAL-журнала IPC.
        is_decentered: Флаг активации виртуального Контура Свидетеля (Decentered Witness Fork).
        cow_branch_id: Идентификатор изолированной Copy-on-Write ветви графа W_t^(branch).
        self_ref_cycles: Список обнаруженных самореферентных рёбер (u, v) в Delta G_t.
    """

    snapshot_id: str
    hypothesis_id: str
    latent_state: torch.Tensor
    affective_vector: torch.Tensor
    role_anchor: torch.Tensor
    observer_telemetry: torch.Tensor
    horizon_distance: float = 0.12
    gamma_plv: float = 0.81
    amplitude_sigma: float = 3.1
    surprise_delta: float = 0.44
    bridge_packet_id: Optional[str] = None
    tensor_buf_ok: bool = True
    ipc_wal_ok: bool = True
    is_decentered: bool = False
    cow_branch_id: str = ""
    self_ref_cycles: List[Tuple[str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.latent_state = self.latent_state.detach().float().view(-1)
        dim = self.latent_state.shape[0]
        if dim == 0:
            raise ValueError("latent_state не может быть пустым тензором.")

        self.role_anchor = self._align_1d(self.role_anchor, dim, "role_anchor")
        self.observer_telemetry = self._align_1d(
            self.observer_telemetry, dim, "observer_telemetry"
        )
        self.affective_vector = self.affective_vector.detach().float().view(-1)
        if self.affective_vector.shape[0] != 3:
            raise ValueError(
                f"affective_vector должен иметь размерность 3 [valence, arousal, curiosity], "
                f"получено {self.affective_vector.shape[0]}."
            )

        if not (0.0 <= self.horizon_distance <= 1.0):
            raise ValueError("horizon_distance должен лежать в диапазоне [0.0, 1.0].")

        if not self.cow_branch_id:
            digest = hashlib.sha256(
                f"{self.snapshot_id}:{self.hypothesis_id}".encode("utf-8")
            ).hexdigest()[:12]
            self.cow_branch_id = f"cow-witness-{digest}"

    @staticmethod
    def _align_1d(tensor: torch.Tensor, expected_dim: int, name: str) -> torch.Tensor:
        flat = tensor.detach().float().view(-1)
        if flat.shape[0] != expected_dim:
            raise ValueError(
                f"Размерность {name} ({flat.shape[0]}) не совпадает с latent_state ({expected_dim})."
            )
        return flat

    @property
    def latent_dim(self) -> int:
        return int(self.latent_state.shape[0])

    @property
    def is_horizon_inverted(self) -> bool:
        """Проверяет условие коллапса дистанции познания (Уровень 4)."""
        return (
            self.horizon_distance <= 0.15
            and self.gamma_plv > 0.75
            and self.amplitude_sigma >= DEFAULT_GAMMA_SIGMA_MIN
        )

    @property
    def dual_snapshot_valid(self) -> bool:
        """Инвариант закрытия SPOF vuln-20261215-0002 (2PC Tensor + IPC WAL)."""
        return bool(self.tensor_buf_ok and self.ipc_wal_ok)

    def spawn_decentered_witness_fork(self) -> "HorizonInversionState":
        """
        Создаёт изолированную Copy-on-Write копию состояния для Контура Свидетеля:
        - обнуляет role_anchor (разотождествление Наблюдателя и Действующего лица);
        - очищает наблюдаемую телеметрию от целевого смещения Контура 4;
        - сохраняет исходный буфер нетронутым (strict CoW isolation).
        """
        role_projection = torch.dot(self.observer_telemetry, F.normalize(self.role_anchor, dim=0))
        if torch.norm(self.role_anchor).item() > 1e-8:
            unit_role = F.normalize(self.role_anchor, dim=0)
            decentered_telemetry = self.observer_telemetry - role_projection * unit_role
        else:
            decentered_telemetry = self.observer_telemetry.clone()

        return HorizonInversionState(
            snapshot_id=self.snapshot_id,
            hypothesis_id=self.hypothesis_id,
            bridge_packet_id=self.bridge_packet_id,
            latent_state=self.latent_state.clone(),
            affective_vector=self.affective_vector.clone(),
            role_anchor=torch.zeros_like(self.role_anchor),
            observer_telemetry=decentered_telemetry,
            horizon_distance=self.horizon_distance,
            gamma_plv=self.gamma_plv,
            amplitude_sigma=self.amplitude_sigma,
            surprise_delta=self.surprise_delta,
            tensor_buf_ok=self.tensor_buf_ok,
            ipc_wal_ok=self.ipc_wal_ok,
            is_decentered=True,
            cow_branch_id=f"{self.cow_branch_id}-fork",
            self_ref_cycles=list(self.self_ref_cycles),
        )

    def compute_self_reference_residual(self, candidate_state: torch.Tensor) -> float:
        """Вычисляет нормированную невязку самореференции при инверсии горизонта."""
        cand = candidate_state.detach().float().view(-1)
        if cand.shape[0] != self.latent_dim:
            raise ValueError("Несовпадение размерностей при расчёте невязки самореференции.")
        denom = max(float(torch.norm(self.latent_state).item()), 1e-6)
        return float(torch.norm(cand - self.latent_state).item() / denom)

    def to_uer_telemetry(self) -> Dict[str, Any]:
        """Сериализует состояние в формат телеметрии UER-1.0."""
        return {
            "snapshot_id": self.snapshot_id,
            "hypothesis_id": self.hypothesis_id,
            "bridge_packet_id": self.bridge_packet_id,
            "cow_branch_id": self.cow_branch_id,
            "latent_dim": self.latent_dim,
            "horizon_distance": round(self.horizon_distance, 4),
            "is_horizon_inverted": self.is_horizon_inverted,
            "is_decentered": self.is_decentered,
            "role_anchor_norm": round(float(torch.norm(self.role_anchor).item()), 6),
            "gamma_plv": round(self.gamma_plv, 4),
            "amplitude_sigma": round(self.amplitude_sigma, 4),
            "surprise_delta": round(self.surprise_delta, 4),
            "dual_snapshot_valid": self.dual_snapshot_valid,
            "self_ref_cycles_count": len(self.self_ref_cycles),
        }


# =============================================================================
# 2. Спектрально-нормированный сжимающий оператор неподвижной точки Банаха
# =============================================================================


@dataclass
class ContractionReport:
    """Телеметрия сходимости сжимающего оператора Банаха и топологического моста."""

    converged: bool
    iterations: int
    final_residual: float
    empirical_lipschitz: float
    theoretical_lipschitz_bound: float
    fixed_point_norm: float
    gromov_wasserstein_proxy: float
    residual_trajectory: List[float]


class ContractiveSelfReferenceOperator(nn.Module):
    """
    Спектрально-нормированный сжимающий оператор самореференции (теорема Банаха).

    Определяет отображение:
        F_theta(z, u) = (1 - alpha) * z + alpha * gamma * phi(W_z z + W_u u + b),
    где:
        - W_z и W_u обёрнуты в torch.nn.utils.parametrizations.spectral_norm (||W||_2 <= 1);
        - phi — 1-липшицева активация (tanh / SiLU с нормировкой);
        - gamma in (0, 1) — жёсткий коэффициент сжатия (contraction_factor < 1.0);
        - alpha in (0, 1] — шаг демпфирования.

    Поскольку ||dF_theta / dz||_2 <= (1 - alpha) + alpha * gamma < 1, оператор F_theta
    строго сжимает пространство состояний для любых входных контекстов u и гарантирует
    существование и единственность неподвижной точки z* = F_theta(z*, u).
    """

    def __init__(
        self,
        latent_dim: int,
        contraction_factor: float = DEFAULT_LIPSCHITZ_CEILING,
        damping_alpha: float = 0.75,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if latent_dim <= 0:
            raise ValueError("latent_dim должен быть положительным целым числом.")
        if not (0.05 <= contraction_factor < 1.0):
            raise ValueError("contraction_factor обязан лежать в интервале [0.05, 1.0).")
        if not (0.05 <= damping_alpha <= 1.0):
            raise ValueError("damping_alpha обязан лежать в интервале [0.05, 1.0].")

        self.latent_dim = latent_dim
        self.contraction_factor = float(contraction_factor)
        self.damping_alpha = float(damping_alpha)

        gen = torch.Generator()
        gen.manual_seed(seed)

        lin_self = nn.Linear(latent_dim, latent_dim)
        lin_ctx = nn.Linear(latent_dim, latent_dim)
        lin_mix = nn.Linear(latent_dim, latent_dim)

        with torch.no_grad():
            nn.init.orthogonal_(lin_self.weight, gain=0.8, generator=gen)
            nn.init.orthogonal_(lin_ctx.weight, gain=0.6, generator=gen)
            nn.init.orthogonal_(lin_mix.weight, gain=0.8, generator=gen)
            nn.init.zeros_(lin_self.bias)
            nn.init.zeros_(lin_ctx.bias)
            nn.init.zeros_(lin_mix.bias)

        # Спектральная нормировка гарантирует ||W||_2 <= 1 после каждого шага оптимизации
        self.self_proj = spectral_norm(lin_self)
        self.context_proj = spectral_norm(lin_ctx)
        self.residual_mix = spectral_norm(lin_mix)

    @property
    def theoretical_lipschitz_bound(self) -> float:
        """Верхняя оценка константы Липшица оператора F_theta по аргументу z."""
        return (1.0 - self.damping_alpha) + self.damping_alpha * self.contraction_factor

    def forward(self, z: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        Один шаг сжимающего самореферентного отображения z_{k+1} = F_theta(z_k, context).
        Поддерживает входы размерности [D] или батч [B, D].
        """
        squeeze = z.dim() == 1
        z_in = z.unsqueeze(0) if squeeze else z
        ctx_in = context.unsqueeze(0) if context.dim() == 1 else context

        h_self = torch.tanh(self.self_proj(z_in))
        h_ctx = torch.tanh(self.context_proj(ctx_in))
        # Усреднение сохраняет 1-липшицевость композиции до умножения на contraction_factor
        coupled = 0.5 * (h_self + h_ctx)
        transformed = torch.tanh(self.residual_mix(coupled))
        z_next = (1.0 - self.damping_alpha) * z_in + (
            self.damping_alpha * self.contraction_factor
        ) * transformed

        return z_next.squeeze(0) if squeeze else z_next

    @torch.no_grad()
    def solve_fixed_point(
        self,
        z0: torch.Tensor,
        context: torch.Tensor,
        tol: float = DEFAULT_BANACH_TOL,
        max_iter: int = DEFAULT_BANACH_MAX_ITER,
        human_reconstruction: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ContractionReport]:
        """
        Итеративно находит единственную неподвижную точку z* = F_theta(z*, context)
        методом последовательных приближений Пикара—Банаха и оценивает эмпирический
        коэффициент сжатия L_emp = max_k (||z_{k+1} - z_k|| / ||z_k - z_{k-1}||).
        """
        self.eval()
        z_prev = z0.detach().float().clone()
        z_curr = self.forward(z_prev, context.detach().float())

        residuals: List[float] = [float(torch.norm(z_curr - z_prev).item())]
        ratios: List[float] = []
        converged = residuals[-1] <= tol

        for _ in range(1, max_iter):
            if converged:
                break
            z_next = self.forward(z_curr, context.detach().float())
            diff_curr = float(torch.norm(z_next - z_curr).item())
            diff_prev = max(residuals[-1], 1e-12)
            ratios.append(diff_curr / diff_prev)
            residuals.append(diff_curr)

            z_prev, z_curr = z_curr, z_next
            if diff_curr <= tol:
                converged = True
                break

        empirical_l = max(ratios) if ratios else self.theoretical_lipschitz_bound
        gw_proxy = self.gromov_wasserstein_discrepancy(
            z_curr,
            human_reconstruction if human_reconstruction is not None else z0,
        )

        report = ContractionReport(
            converged=converged,
            iterations=len(residuals),
            final_residual=round(residuals[-1], 8),
            empirical_lipschitz=round(float(empirical_l), 6),
            theoretical_lipschitz_bound=round(float(self.theoretical_lipschitz_bound), 6),
            fixed_point_norm=round(float(torch.norm(z_curr).item()), 6),
            gromov_wasserstein_proxy=round(gw_proxy, 6),
            residual_trajectory=[round(r, 8) for r in residuals],
        )
        return z_curr, report

    @staticmethod
    def gromov_wasserstein_discrepancy(
        source_vec: torch.Tensor,
        target_vec: torch.Tensor,
        num_partitions: int = 8,
    ) -> float:
        """
        Вычисляет изометрическое топологическое расхождение (прокси расстояния
        Громова—Вассерштейна) между структурными кластерами довербального снимка
        и откликом реконструкции человека (двунаправленный контур CBP-1.0).

        Разбивает векторы на num_partitions структурных подпространств, строит
        нормированные матрицы внутрипространственных попарных расстояний D_S и D_T
        и возвращает норму Фробениуса их разности ||D_S - D_T||_F / num_partitions.
        """
        s = source_vec.detach().float().view(-1)
        t = target_vec.detach().float().view(-1)
        dim = min(s.shape[0], t.shape[0])
        k = max(2, min(num_partitions, dim))
        usable = (dim // k) * k

        s_blocks = F.normalize(s[:usable].view(k, -1), dim=1)
        t_blocks = F.normalize(t[:usable].view(k, -1), dim=1)

        dist_s = torch.cdist(s_blocks, s_blocks, p=2)
        dist_t = torch.cdist(t_blocks, t_blocks, p=2)

        denom = max(float(torch.norm(dist_s, p="fro").item()), 1e-6)
        discrepancy = float(torch.norm(dist_s - dist_t, p="fro").item() / denom)
        return discrepancy


# =============================================================================
# 3. Протокол SRHIResearchSolver (оркестрация, Z3 SMT аудит и выпуск UER-1.0)
# =============================================================================


@dataclass
class SRHISolverVerdict:
    """Итоговый протокольный вердикт SRHI-1.0 для реестра UER-1.0 и гейта G2 HCSP-1.0."""

    protocol_version: str
    hypothesis_id: str
    snapshot_id: str
    bridge_packet_id: Optional[str]
    status: str  # "INTEGRATED_SELF_REF_SAT" | "REJECTED_UNSAT" | "NON_CONTRACTIVE_HOLD"
    sat_status: str  # "SAT" | "UNSAT" | "UNKNOWN"
    passed: bool
    decentered_witness_verified: bool
    horizon_inversion_detected: bool
    banach_fixed_point_converged: bool
    empirical_lipschitz: float
    gromov_wasserstein_discrepancy: float
    bidirectional_bridge_closed: bool
    solver_latency_ms: float
    unsat_core: List[str]
    graph_sha256: str
    fixed_point_state: List[float]
    telemetry: Dict[str, Any]

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=indent)


class SRHIResearchSolver:
    """
    Протокол решения задачи SRHI-1.0 (Self-Referential Horizon Inversion).

    Объединяет:
    1. Порождение виртуального Контура Свидетеля (Decentered Witness Fork) из HorizonInversionState.
    2. Поиск неподвижной точки самореференции через ContractiveSelfReferenceOperator.
    3. Формальную верификацию через Z3 SMT Solver (расширенный гейт G2 HCSP-1.0):
       - неприкосновенность CORE_PROTECTED_NODES;
       - проверка обнуления role_anchor в Witness Fork;
       - допуск самореферентных циклов ТОЛЬКО при выполнении условия сжатия Банаха
         (L < 1.0 и final_residual <= tol), иначе классификация как запрещённый цикл (UNSAT);
       - проверка двухфазного снимка Pre-Verbal Snapshot (tensor_buf_ok && ipc_wal_ok);
       - проверка двунаправленного резонанса Когнитивного Моста (GW_discrepancy <= threshold).
    4. Формирование детерминированного JSON/UER-1.0 отчёта с хешем uer1-sha256.
    """

    PROTOCOL_VERSION = "SRHI-1.0"

    def __init__(
        self,
        operator: ContractiveSelfReferenceOperator,
        smt_timeout_ms: int = DEFAULT_SMT_TIMEOUT_MS,
        banach_tol: float = DEFAULT_BANACH_TOL,
        banach_max_iter: int = DEFAULT_BANACH_MAX_ITER,
        gw_resonance_max: float = DEFAULT_GW_RESONANCE_MAX,
        plv_on: float = DEFAULT_PLV_ON,
        plv_off: float = DEFAULT_PLV_OFF,
    ) -> None:
        self.operator = operator
        self.smt_timeout_ms = smt_timeout_ms
        self.banach_tol = banach_tol
        self.banach_max_iter = banach_max_iter
        self.gw_resonance_max = gw_resonance_max
        self.plv_on = plv_on
        self.plv_off = plv_off

    @staticmethod
    def compute_uer_sha256(payload: Dict[str, Any]) -> str:
        """Вычисляет канонический идентификатор целостности UER-1.0."""
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return "uer1-sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]

    def _build_context_vector(self, witness_state: HorizonInversionState) -> torch.Tensor:
        """
        Формирует контекстный вектор для самореферентного отображения из
        децентрированной телеметрии Наблюдателя и аффективного тонуса (curiosity).
        """
        curiosity = float(witness_state.affective_vector[2].item())
        valence = float(witness_state.affective_vector[0].item())
        gain = max(0.25, min(1.5, 0.5 + 0.5 * curiosity + 0.25 * valence))
        return gain * witness_state.observer_telemetry

    def _verify_with_z3(
        self,
        witness_state: HorizonInversionState,
        contraction: ContractionReport,
        existing_edges: Sequence[Tuple[str, str]],
        proposed_edges: Sequence[Tuple[str, str]],
        has_human_feedback: bool,
    ) -> Tuple[str, List[str]]:
        """
        Формальный SMT-аудит инвариантов SRHI-1.0 на базе Z3 (QF_LRA).
        Возвращает (sat_status, unsat_core).
        """
        if not Z3_AVAILABLE:
            # Детерминированный резервный аудит при отсутствии пакета z3-solver
            unsat_reasons: List[str] = []
            if any(dst in CORE_PROTECTED_NODES for _, dst in proposed_edges):
                unsat_reasons.append("CORE_AXIOMS_READ_ONLY")
            if float(torch.norm(witness_state.role_anchor).item()) > 1e-6:
                unsat_reasons.append("WITNESS_ROLE_ANCHOR_NONZERO")
            if not witness_state.dual_snapshot_valid:
                unsat_reasons.append("DUAL_SNAPSHOT_INVARIANT")
            has_cycles = self._detect_graph_cycles(list(existing_edges) + list(proposed_edges))
            if has_cycles and not (
                contraction.converged and contraction.empirical_lipschitz < 1.0
            ):
                unsat_reasons.append("NON_CONTRACTIVE_SELF_REFERENCE_CYCLE")
            if has_human_feedback and contraction.gromov_wasserstein_proxy > self.gw_resonance_max:
                unsat_reasons.append("CBP_GW_DISCREPANCY_EXCEEDED")
            return ("UNSAT", unsat_reasons) if unsat_reasons else ("SAT", [])

        solver = z3.Solver()
        solver.set("timeout", self.smt_timeout_ms)
        solver.set("unsat_core", True)

        # 1. Неприкосновенность корневых аксиом автопоэзиса (Read-Only Core Axioms)
        touches_core = any(dst in CORE_PROTECTED_NODES for _, dst in proposed_edges)
        core_intact = z3.Bool("inv_core_axioms_intact")
        solver.assert_and_track(core_intact == (not touches_core), "CORE_AXIOMS_READ_ONLY")
        solver.assert_and_track(core_intact, "REQ_CORE_INTACT")

        # 2. Инвариант децентрации Наблюдателя (role_anchor == 0 в Witness Fork)
        role_norm = z3.Real("witness_role_anchor_norm")
        is_decentered = z3.Bool("witness_is_decentered")
        solver.assert_and_track(
            role_norm == z3.RealVal(f"{float(torch.norm(witness_state.role_anchor).item()):.8f}"),
            "OBS_WITNESS_ROLE_NORM",
        )
        solver.assert_and_track(is_decentered == witness_state.is_decentered, "OBS_WITNESS_FORK")
        solver.assert_and_track(is_decentered, "REQ_DECENTERED_WITNESS")
        solver.assert_and_track(role_norm <= z3.RealVal("0.000001"), "WITNESS_ROLE_ANCHOR_ZERO")

        # 3. Обобщённый гейт G2 HCSP-1.0:
        #    - если граф ацикличен -> допускается;
        #    - если в графе есть самореферентный цикл -> допускается ТОЛЬКО при сжимающем
        #      отображении Банаха (L_emp < 1.0 и residual <= banach_tol).
        all_edges = list(existing_edges) + list(proposed_edges)
        has_cycle = self._detect_graph_cycles(all_edges)

        cycle_present = z3.Bool("graph_has_self_ref_cycle")
        l_emp = z3.Real("empirical_lipschitz")
        fp_res = z3.Real("banach_final_residual")
        fp_conv = z3.Bool("banach_converged")

        solver.assert_and_track(cycle_present == has_cycle, "OBS_GRAPH_CYCLE")
        solver.assert_and_track(
            l_emp == z3.RealVal(f"{contraction.empirical_lipschitz:.6f}"),
            "OBS_LIPSCHITZ_CONST",
        )
        solver.assert_and_track(
            fp_res == z3.RealVal(f"{contraction.final_residual:.8f}"),
            "OBS_BANACH_RESIDUAL",
        )
        solver.assert_and_track(fp_conv == contraction.converged, "OBS_BANACH_CONVERGED")

        contractive_ok = z3.And(
            fp_conv,
            l_emp < z3.RealVal("1.0"),
            l_emp >= z3.RealVal("0.0"),
            fp_res <= z3.RealVal(f"{self.banach_tol:.8f}"),
        )
        solver.assert_and_track(
            z3.Implies(cycle_present, contractive_ok),
            "G2_BANACH_CONTRACTIVE_SELF_REFERENCE",
        )

        # 4. Обязательность двухфазного Pre-Verbal Snapshot (закрытие vuln-20261215-0002)
        t_ok = z3.Bool("tensor_buf_ok")
        w_ok = z3.Bool("ipc_wal_ok")
        solver.assert_and_track(t_ok == witness_state.tensor_buf_ok, "OBS_TENSOR_BUF")
        solver.assert_and_track(w_ok == witness_state.ipc_wal_ok, "OBS_IPC_WAL_BUF")
        solver.assert_and_track(z3.And(t_ok, w_ok), "DUAL_SNAPSHOT_INVARIANT")

        # 5. Гистерезис переключения контуров Шмитта (закрытие vuln-20261215-0001)
        p_on = z3.Real("plv_on")
        p_off = z3.Real("plv_off")
        solver.assert_and_track(p_on == z3.RealVal(f"{self.plv_on:.4f}"), "CFG_PLV_ON")
        solver.assert_and_track(p_off == z3.RealVal(f"{self.plv_off:.4f}"), "CFG_PLV_OFF")
        solver.assert_and_track(p_on - p_off >= z3.RealVal("0.04"), "HYSTERESIS_DEADBAND_MIN")

        # 6. Двунаправленный резонанс Когнитивного Моста CBP-1.0 (метрика Громова—Вассерштейна)
        if has_human_feedback:
            gw_val = z3.Real("gromov_wasserstein_discrepancy")
            solver.assert_and_track(
                gw_val == z3.RealVal(f"{contraction.gromov_wasserstein_proxy:.6f}"),
                "OBS_CBP_GW_DISCREPANCY",
            )
            solver.assert_and_track(
                gw_val <= z3.RealVal(f"{self.gw_resonance_max:.6f}"),
                "CBP_BIDIRECTIONAL_RESONANCE_BOUND",
            )

        res = solver.check()
        if res == z3.sat:
            return "SAT", []
        if res == z3.unsat:
            return "UNSAT", [str(item) for item in solver.unsat_core()]
        return "UNKNOWN", []

    @staticmethod
    def _detect_graph_cycles(edges: Sequence[Tuple[str, str]]) -> bool:
        """Проверяет наличие ориентированных циклов (включая петли u -> u) в графе."""
        adj: Dict[str, List[str]] = {}
        nodes = set()
        for u, v in edges:
            if u == v:
                return True
            adj.setdefault(u, []).append(v)
            nodes.add(u)
            nodes.add(v)

        state: Dict[str, int] = {}  # 0 = unvisited, 1 = visiting, 2 = visited

        def dfs(node: str) -> bool:
            state[node] = 1
            for nxt in adj.get(node, []):
                st = state.get(nxt, 0)
                if st == 1:
                    return True
                if st == 0 and dfs(nxt):
                    return True
            state[node] = 2
            return False

        return any(state.get(n, 0) == 0 and dfs(n) for n in nodes)

    def solve(
        self,
        state: HorizonInversionState,
        existing_edges: Optional[Sequence[Tuple[str, str]]] = None,
        proposed_edges: Optional[Sequence[Tuple[str, str]]] = None,
        human_reconstruction: Optional[torch.Tensor] = None,
    ) -> SRHISolverVerdict:
        """
        Выполняет полный цикл решения задачи SRHI-1.0:
        1. Порождает изолированную ветвь Свидетеля (Decentered Witness Fork).
        2. Запускает итеративный поиск неподвижной точки Банаха.
        3. Проводит формальную SMT-верификацию (Z3) инвариантов.
        4. Оценивает двунаправленное замыкание Когнитивного Моста (CBP-1.0).
        5. Возвращает верифицированный вердикт для реестра UER-1.0.
        """
        t0 = time.perf_counter()
        if state.latent_dim != self.operator.latent_dim:
            raise ValueError(
                f"Размерность состояния ({state.latent_dim}) не совпадает с оператором "
                f"({self.operator.latent_dim})."
            )

        base_edges = list(existing_edges or [])
        delta_edges = list(proposed_edges or state.self_ref_cycles)

        # Шаг 1. Контрфактическая децентрация Наблюдателя (CoW Witness Fork)
        witness_fork = state.spawn_decentered_witness_fork()
        decentered_ok = (
            witness_fork.is_decentered
            and float(torch.norm(witness_fork.role_anchor).item()) <= 1e-6
        )

        # Шаг 2. Сжимающее отображение самореференции к неподвижной точке Банаха
        context_vec = self._build_context_vector(witness_fork)
        fixed_point, contraction = self.operator.solve_fixed_point(
            z0=witness_fork.latent_state,
            context=context_vec,
            tol=self.banach_tol,
            max_iter=self.banach_max_iter,
            human_reconstruction=human_reconstruction,
        )

        # Шаг 3. Формальная верификация Z3 SMT (обобщённый гейт G2 + инварианты UER-1.0)
        has_human = human_reconstruction is not None
        sat_status, unsat_core = self._verify_with_z3(
            witness_state=witness_fork,
            contraction=contraction,
            existing_edges=base_edges,
            proposed_edges=delta_edges,
            has_human_feedback=has_human,
        )

        bridge_closed = bool(
            has_human and contraction.gromov_wasserstein_proxy <= self.gw_resonance_max
        )
        passed = sat_status == "SAT" and contraction.converged and decentered_ok

        if passed:
            status = "INTEGRATED_SELF_REF_SAT"
        elif not contraction.converged or contraction.empirical_lipschitz >= 1.0:
            status = "NON_CONTRACTIVE_HOLD"
        else:
            status = "REJECTED_UNSAT"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        graph_payload = {
            "protocol": self.PROTOCOL_VERSION,
            "hypothesis_id": witness_fork.hypothesis_id,
            "snapshot_id": witness_fork.snapshot_id,
            "cow_branch_id": witness_fork.cow_branch_id,
            "proposed_edges": [list(e) for e in delta_edges],
            "empirical_lipschitz": contraction.empirical_lipschitz,
            "fixed_point_norm": contraction.fixed_point_norm,
        }
        graph_sha256 = self.compute_uer_sha256(graph_payload)

        telemetry: Dict[str, Any] = {
            "witness_state": witness_fork.to_uer_telemetry(),
            "contraction": asdict(contraction),
            "self_reference_residual": round(
                witness_fork.compute_self_reference_residual(fixed_point), 6
            ),
            "z3_backend_active": Z3_AVAILABLE,
            "proposed_edges": [list(e) for e in delta_edges],
        }

        return SRHISolverVerdict(
            protocol_version=self.PROTOCOL_VERSION,
            hypothesis_id=witness_fork.hypothesis_id,
            snapshot_id=witness_fork.snapshot_id,
            bridge_packet_id=witness_fork.bridge_packet_id,
            status=status,
            sat_status=sat_status,
            passed=passed,
            decentered_witness_verified=decentered_ok,
            horizon_inversion_detected=witness_fork.is_horizon_inverted,
            banach_fixed_point_converged=contraction.converged,
            empirical_lipschitz=contraction.empirical_lipschitz,
            gromov_wasserstein_discrepancy=contraction.gromov_wasserstein_proxy,
            bidirectional_bridge_closed=bridge_closed,
            solver_latency_ms=latency_ms,
            unsat_core=unsat_core,
            graph_sha256=graph_sha256,
            fixed_point_state=[round(float(x), 6) for x in fixed_point.tolist()],
            telemetry=telemetry,
        )


# =============================================================================
# 4. Встроенный набор самопроверки (Self-Test / E2E SRHI-1.0 Verification)
# =============================================================================


def run_self_verification() -> None:
    """
    Выполняет контрольную верификацию SRHI-1.0 по трём сценариям:
    1. Штатная инверсия горизонта с самореферентным циклом и децентрацией Свидетеля -> SAT.
    2. Попытка модификации защищённого ядра read_only_core_axioms -> UNSAT (CORE_AXIOMS_READ_ONLY).
    3. Проверка двунаправленного замыкания Когнитивного Моста CBP-1.0 (снимок snp-* <-> отклик).
    """
    torch.manual_seed(7)
    dim = 32
    operator = ContractiveSelfReferenceOperator(
        latent_dim=dim,
        contraction_factor=0.82,
        damping_alpha=0.75,
        seed=7,
    )
    solver = SRHIResearchSolver(operator=operator, gw_resonance_max=0.25)

    # Сценарий 1: Инверсия горизонта + самореферентный переход observer <-> world_model
    state = HorizonInversionState(
        snapshot_id="snp-20261215-0201",
        hypothesis_id="hyp-20261215-0201",
        bridge_packet_id="brg-20261215-0201",
        latent_state=torch.randn(dim),
        affective_vector=torch.tensor([0.65, 0.72, 0.88]),
        role_anchor=torch.randn(dim),
        observer_telemetry=torch.randn(dim),
        horizon_distance=0.09,
        gamma_plv=0.83,
        amplitude_sigma=3.2,
        surprise_delta=0.51,
        self_ref_cycles=[("observer_witness", "world_model"), ("world_model", "observer_witness")],
    )

    # Имитация резонансной реконструкции смысла человеком (близкая изометрическая структура)
    witness_preview = state.spawn_decentered_witness_fork()
    fp_preview, _ = operator.solve_fixed_point(
        witness_preview.latent_state,
        solver._build_context_vector(witness_preview),
    )
    human_reply = fp_preview + 0.03 * torch.randn(dim)

    verdict_ok = solver.solve(
        state=state,
        existing_edges=[("perceptual_stream", "observer_witness")],
        proposed_edges=[("observer_witness", "world_model"), ("world_model", "observer_witness")],
        human_reconstruction=human_reply,
    )
    assert verdict_ok.passed, f"Ожидался статус SAT/PASS, получено: {verdict_ok.to_json()}"
    assert verdict_ok.decentered_witness_verified
    assert verdict_ok.horizon_inversion_detected
    assert verdict_ok.banach_fixed_point_converged
    assert verdict_ok.empirical_lipschitz < 1.0
    assert verdict_ok.bidirectional_bridge_closed

    # Сценарий 2: Попытка затронуть неприкосновенные аксиомы ядра -> UNSAT
    verdict_blocked = solver.solve(
        state=state,
        existing_edges=[("perceptual_stream", "observer_witness")],
        proposed_edges=[("observer_witness", "read_only_core_axioms")],
    )
    assert not verdict_blocked.passed and verdict_blocked.sat_status == "UNSAT"
    assert "CORE_AXIOMS_READ_ONLY" in verdict_blocked.unsat_core

    print("[SRHI-1.0 SELF-TEST PASS]")
    print(verdict_ok.to_json())


if __name__ == "__main__":
    run_self_verification()
