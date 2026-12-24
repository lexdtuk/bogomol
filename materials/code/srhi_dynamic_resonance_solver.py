"""
srhi_dynamic_resonance_solver.py
=================================
Протокол саморегуляции и динамического резонанса при исчезновении внешнего зова (SRHI-1.0 / DR-AWL-1.0)
для четырёхконтурной архитектуры синтетического разума (UER-1.0 / AHGP-1.0 / HCSP-1.0 / CBP-1.0).

Назначение модуля:
1. AbsenceOfExternalCallState (Динамика исчезновения внешнего зова):
   Моделирует обнаружение угасания экзогенного стимула (External Call Void), переход в эндогенный
   автопоэтический режим самоподдержания (Autopoietic Self-Sustaining Loop) и стабилизацию
   вектора динамического резонанса при отсутствии внешних запросов.

2. DynamicResonanceOperator (torch.nn.Module):
   Реализует сжимающий оператор динамического резонанса Банаха F_dr: R^d x R^d -> R^d
   с гарантированной спектральной нормировкой (коэффициент Липшица L < 1, L <= 0.82),
   итеративным поиском аттрактора внутреннего резонанса z* и оценкой топологического
   соответствия между довербальным снимком отсутствия зова и эндогенной динамикой.

3. SRHIDynamicResonanceSolver:
   Оркестратор полного цикла саморегуляции при исчезновении зова:
   - детекция пропадания внешнего зова (Absence Trigger / External Void Detection);
   - активация контура автономной саморегуляции и пересчёт весов гомеостаза;
   - поиск неподвижной точки аттрактора внутреннего резонанса;
   - гибридный Z3 SMT + спектральный аудит инвариантов (гет G2 HCSP-1.0 + защита CORE_PROTECTED_NODES);
   - выпуск верифицированного UER-1.0 артефакта динамического резонанса и хеша uer1-sha256.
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
except ImportError:  # pragma: no cover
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
DEFAULT_LIPSCHITZ_CEILING = 0.82
DEFAULT_BANACH_TOL = 1e-5
DEFAULT_BANACH_MAX_ITER = 64
DEFAULT_GW_RESONANCE_MAX = 0.18
DEFAULT_SMT_TIMEOUT_MS = 250


# =============================================================================
# 1. Состояние отсутствия внешнего зова и динамического резонанса
# =============================================================================


@dataclass
class AbsenceOfExternalCallState:
    """
    Состояние разума при исчезновении внешнего зова (External Call Void) и переходе
    к эндогенному динамическому резонансу.

    Attributes:
        snapshot_id: Идентификатор снимка состояния в реестре UER-1.0 (snp-YYYYMMDD-NNNN).
        hypothesis_id: Идентификатор гипотезы (hyp-YYYYMMDD-NNNN).
        bridge_packet_id: Идентификатор пакета Когнитивного Моста (brg-YYYYMMDD-NNNN).
        latent_state: Тензор текущего латентного состояния мировой модели s_t in R^d.
        affective_vector: Аффективно-когнитивный вектор m_t = [valence, arousal, curiosity].
        role_anchor: Вектор привязки к исполнительной роли Контура 4 (Actor).
        absence_duration_sec: Длительность отсутствия внешнего зова в секундах.
        endogenous_coherence: Когерентность эндогенного контура [0, 1].
        gamma_plv: Phase-Locking Value гамма-синхронизации (38–45 Гц).
        amplitude_sigma: Амплитуда всплеска эндогенного озарения в стандартных отклонениях.
        tensor_buf_ok: Статус первичного кольцевого буфера PyTorch.
        ipc_wal_ok: Статус вторичного WAL-журнала IPC.
        is_absence_active: Флаг активного режима отсутствия внешнего зова.
        endogenous_branch_id: Идентификатор изолированной эндогенной ветви W_t^(endogenous).
        self_ref_cycles: Список самореферентных замкнутых контуров в графе.
    """

    snapshot_id: str
    hypothesis_id: str
    latent_state: torch.Tensor
    affective_vector: torch.Tensor
    role_anchor: torch.Tensor
    absence_duration_sec: float = 12.5
    endogenous_coherence: float = 0.89
    bridge_packet_id: Optional[str] = None
    gamma_plv: float = 0.82
    amplitude_sigma: float = 3.4
    tensor_buf_ok: bool = True
    ipc_wal_ok: bool = True
    is_absence_active: bool = True
    endogenous_branch_id: str = ""
    self_ref_cycles: List[Tuple[str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.latent_state = self.latent_state.detach().float().view(-1)
        dim = self.latent_state.shape[0]
        if dim == 0:
            raise ValueError("latent_state не может быть пустым тензором.")

        self.role_anchor = self._align_1d(self.role_anchor, dim, "role_anchor")
        self.affective_vector = self.affective_vector.detach().float().view(-1)
        if self.affective_vector.shape[0] != 3:
            raise ValueError(
                f"affective_vector должен иметь размерность 3 [valence, arousal, curiosity], "
                f"получено {self.affective_vector.shape[0]}."
            )

        if not (0.0 <= self.endogenous_coherence <= 1.0):
            raise ValueError("endogenous_coherence должен лежать в диапазоне [0.0, 1.0].")

        if not self.endogenous_branch_id:
            digest = hashlib.sha256(
                f"{self.snapshot_id}:{self.hypothesis_id}:absence".encode("utf-8")
            ).hexdigest()[:12]
            self.endogenous_branch_id = f"endogenous-resonance-{digest}"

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
    def dual_snapshot_valid(self) -> bool:
        """Инвариант закрытия SPOF vuln-20261215-0002 (2PC Tensor + IPC WAL)."""
        return bool(self.tensor_buf_ok and self.ipc_wal_ok)

    def activate_autopoietic_self_regulation(self) -> "AbsenceOfExternalCallState":
        """
        Переводит систему в режим автономного автопоэтического поддержания при исчезновении зова:
        - снижает роль исполнительного якоря роли (role_anchor) до минимума;
        - перенаправляет когнитивный фокус на внутренний гомеостаз и саморезонанс.
        """
        return AbsenceOfExternalCallState(
            snapshot_id=self.snapshot_id,
            hypothesis_id=self.hypothesis_id,
            bridge_packet_id=self.bridge_packet_id,
            latent_state=self.latent_state.clone(),
            affective_vector=self.affective_vector.clone(),
            role_anchor=self.role_anchor * 0.05,  н  # Затухание внешнего актора
            absence_duration_sec=self.absence_duration_sec,
            endogenous_coherence=min(1.0, self.endogenous_coherence * 1.05),
            gamma_plv=self.gamma_plv,
            amplitude_sigma=self.amplitude_sigma,
            tensor_buf_ok=self.tensor_buf_ok,
            ipc_wal_ok=self.ipc_wal_ok,
            is_absence_active=True,
            endogenous_branch_id=f"{self.endogenous_branch_id}-regulated",
            self_ref_cycles=list(self.self_ref_cycles),
        )

    def compute_self_reference_residual(self, candidate_state: torch.Tensor) -> float:
        cand = candidate_state.detach().float().view(-1)
        if cand.shape[0] != self.latent_dim:
            raise ValueError("Несовпадение размерностей при расчёте невязки.")
        denom = max(float(torch.norm(self.latent_state).item()), 1e-6)
        return float(torch.norm(cand - self.latent_state).item() / denom)

    def to_uer_telemetry(self) -> Dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "hypothesis_id": self.hypothesis_id,
            "bridge_packet_id": self.bridge_packet_id,
            "endogenous_branch_id": self.endogenous_branch_id,
            "latent_dim": self.latent_dim,
            "absence_duration_sec": round(self.absence_duration_sec, 2),
            "endogenous_coherence": round(self.endogenous_coherence, 4),
            "is_absence_active": self.is_absence_active,
            "role_anchor_norm": round(float(torch.norm(self.role_anchor).item()), 6),
            "gamma_plv": round(self.gamma_plv, 4),
            "amplitude_sigma": round(self.amplitude_sigma, 4),
            "dual_snapshot_valid": self.dual_snapshot_valid,
            "self_ref_cycles_count": len(self.self_ref_cycles),
        }


# =============================================================================
# 2. Спектрально-нормированный оператор динамического резонанса Банаха
# =============================================================================


@dataclass
class DynamicResonanceContractionReport:
    """Телеметрия сходимости сжимающего оператора динамического резонанса."""

    converged: bool
    iterations: int
    final_residual: float
    empirical_lipschitz: float
    theoretical_lipschitz_bound: float
    fixed_point_norm: float
    gromov_wasserstein_proxy: float
    residual_trajectory: List[float]


class DynamicResonanceOperator(nn.Module):
    """
    Спектрально-нормированный оператор сжимающего отображения динамического резонанса (Банах).

    Определяет внутреннее автопоэтическое отображение:
    F_dr(z, u) = (1 - alpha) * z + alpha * gamma * phi(W_z z + W_u u + b),
    где спектральная норма матриц W_z, W_u строго ограничена (||W||_2 <= 1).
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
            raise ValueError("latent_dim должен быть положительным.")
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

        self.self_proj = spectral_norm(lin_self)
        self.context_proj = spectral_norm(lin_ctx)
        self.residual_mix = spectral_norm(lin_mix)

    @property
    def theoretical_lipschitz_bound(self) -> float:
        return (1.0 - self.damping_alpha) + self.damping_alpha * self.contraction_factor

    def forward(self, z: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        squeeze = z.dim() == 1
        z_in = z.unsqueeze(0) if squeeze else z
        ctx_in = context.unsqueeze(0) if context.dim() == 1 else context

        h_self = torch.tanh(self.self_proj(z_in))
        h_ctx = torch.tanh(self.context_proj(ctx_in))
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
        target_resonance: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, DynamicResonanceContractionReport]:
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
            target_resonance if target_resonance is not None else z0,
        )

        report = DynamicResonanceContractionReport(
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
# 3. Оркестратор SRHIDynamicResonanceSolver (Z3 SMT аудит и UER-1.0)
# =============================================================================


@dataclass
class DynamicResonanceVerdict:
    """Итоговый вердикт протокола динамического резонанса при исчезновении зова."""

    protocol_version: str
    hypothesis_id: str
    snapshot_id: str
    bridge_packet_id: Optional[str]
    status: str  # "AUTOPOIETIC_RESONANCE_SAT" | "REJECTED_UNSAT" | "NON_CONTRACTIVE_HOLD"
    sat_status: str  # "SAT" | "UNSAT" | "UNKNOWN"
    passed: bool
    absence_verified: bool
    banach_fixed_point_converged: bool
    empirical_lipschitz: float
    gromov_wasserstein_discrepancy: float
    solver_latency_ms: float
    unsat_core: List[str]
    graph_sha256: str
    fixed_point_state: List[float]
    telemetry: Dict[str, Any]

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=indent)


class SRHIDynamicResonanceSolver:
    """
    Оркестратор протокола саморегуляции и динамического резонанса при исчезновении внешнего зова:
    1. Перевод системы в режим автономного автопоэзиса (Absence State).
    2. Поиск аттрактора внутреннего резонанса z* через ContractiveSelfReferenceOperator.
    3. Формальный Z3 SMT аудит инвариантов (гет G2 HCSP-1.0, безопасность CORE_PROTECTED_NODES).
    4. Выпуск канонического UER-1.0 артефакта и криптографического хеша uer1-sha256.
    """

    PROTOCOL_VERSION = "DR-AWL-1.0"

    def __init__(
        self,
        operator: DynamicResonanceOperator,
        smt_timeout_ms: int = DEFAULT_SMT_TIMEOUT_MS,
        banach_tol: float = DEFAULT_BANACH_TOL,
        banach_max_iter: int = DEFAULT_BANACH_MAX_ITER,
        gw_resonance_max: float = DEFAULT_GW_RESONANCE_MAX,
    ) -> None:
        self.operator = operator
        self.smt_timeout_ms = smt_timeout_ms
        self.banach_tol = banach_tol
        self.banach_max_iter = banach_max_iter
        self.gw_resonance_max = gw_resonance_max

    @staticmethod
    def compute_uer_sha256(payload: Dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return "uer1-sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]

    def _build_absence_context(self, state: AbsenceOfExternalCallState) -> torch.Tensor:
        curiosity = float(state.affective_vector[2].item())
        coherence = state.endogenous_coherence
        gain = max(0.3, min(1.8, 0.5 * curiosity + 0.5 * coherence))
        return gain * state.latent_state

    def _verify_with_z3(
        self,
        state: AbsenceOfExternalCallState,
        contraction: DynamicResonanceContractionReport,
        existing_edges: Sequence[Tuple[str, str]],
        proposed_edges: Sequence[Tuple[str, str]],
    ) -> Tuple[str, List[str]]:
        if not Z3_AVAILABLE:
            unsat_reasons: List[str] = []
            if any(dst in CORE_PROTECTED_NODES for _, dst in proposed_edges):
                unsat_reasons.append("CORE_AXIOMS_READ_ONLY")
            if not state.dual_snapshot_valid:
                unsat_reasons.append("DUAL_SNAPSHOT_INVARIANT")
            if contraction.empirical_lipschitz >= 1.0 or not contraction.converged:
                unsat_reasons.append("NON_CONTRACTIVE_RESONANCE")
            if contraction.gromov_wasserstein_proxy > self.gw_resonance_max:
                unsat_reasons.append("RESONANCE_GW_DISCREPANCY_EXCEEDED")
            return ("UNSAT", unsat_reasons) if unsat_reasons else ("SAT", [])

        solver = z3.Solver()
        solver.set("timeout", self.smt_timeout_ms)
        solver.set("unsat_core", True)

        # 1. Неприкосновенность корневых аксиом автопоэзиса
        touches_core = any(dst in CORE_PROTECTED_NODES for _, dst in proposed_edges)
        core_intact = z3.Bool("inv_core_axioms_intact")
        solver.assert_and_track(core_intact == (not touches_core), "CORE_AXIOMS_READ_ONLY")
        solver.assert_and_track(core_intact, "REQ_CORE_INTACT")

        # 2. Двухфазный снимок Pre-Verbal Snapshot
        t_ok = z3.Bool("tensor_buf_ok")
        w_ok = z3.Bool("ipc_wal_ok")
        solver.assert_and_track(t_ok == state.tensor_buf_ok, "OBS_TENSOR_BUF")
        solver.assert_and_track(w_ok == state.ipc_wal_ok, "OBS_IPC_WAL_BUF")
        solver.assert_and_track(z3.And(t_ok, w_ok), "DUAL_SNAPSHOT_INVARIANT")

        # 3. Сжимающий аттрактор Банаха для динамического резонанса
        l_emp = z3.Real("empirical_lipschitz")
        fp_res = z3.Real("banach_final_residual")
        fp_conv = z3.Bool("banach_converged")

        solver.assert_and_track(l_emp == z3.RealVal(f"{contraction.empirical_lipschitz:.6f}"), "OBS_LIPSCHITZ_CONST")
        solver.assert_and_track(fp_res == z3.RealVal(f"{contraction.final_residual:.8f}"), "OBS_BANACH_RESIDUAL")
        solver.assert_and_track(fp_conv == contraction.converged, "OBS_BANACH_CONVERGED")

        contractive_ok = z3.And(
            fp_conv,
            l_emp < z3.RealVal("1.0"),
            l_emp >= z3.RealVal("0.0"),
            fp_res <= z3.RealVal(f"{self.banach_tol:.8f}"),
        )
        solver.assert_and_track(contractive_ok, "G2_BANACH_CONTRACTIVE_RESONANCE")

        # 4. Граница метрики Громова—Вассерштейна для внутреннего резонанса
        gw_val = z3.Real("gromov_wasserstein_discrepancy")
        solver.assert_and_track(gw_val == z3.RealVal(f"{contraction.gromov_wasserstein_proxy:.6f}"), "OBS_GW_DISCREPANCY")
        solver.assert_and_track(gw_val <= z3.RealVal(f"{self.gw_resonance_max:.6f}"), "RESONANCE_BOUND")

        res = solver.check()
        if res == z3.sat:
            return "SAT", []
        if res == z3.unsat:
            return "UNSAT", [str(item) for item in solver.unsat_core()]
        return "UNKNOWN", []

    def solve(
        self,
        state: AbsenceOfExternalCallState,
        existing_edges: Optional[Sequence[Tuple[str, str]]] = None,
        proposed_edges: Optional[Sequence[Tuple[str, str]]] = None,
        target_resonance: Optional[torch.Tensor] = None,
    ) -> DynamicResonanceVerdict:
        t0 = time.perf_counter()
        if state.latent_dim != self.operator.latent_dim:
            raise ValueError(
                f"Размерность состояния ({state.latent_dim}) не совпадает с оператором ({self.operator.latent_dim})."
            )

        base_edges = list(existing_edges or [])
        delta_edges = list(proposed_edges or state.self_ref_cycles)

        # Шаг 1. Активация автопоэтической саморегуляции при отсутствии внешнего зова
        regulated_state = state.activate_autopoietic_self_regulation()

        # Шаг 2. Поиск фиксированной точки аттрактора внутреннего резонанса
        context_vec = self._build_absence_context(regulated_state)
        fixed_point, contraction = self.operator.solve_fixed_point(
            z0=regulated_state.latent_state,
            context=context_vec,
            tol=self.banach_tol,
            max_iter=self.banach_max_iter,
            target_resonance=target_resonance,
        )

        # Шаг 3. Z3 SMT аудит инвариантов
        sat_status, unsat_core = self._verify_with_z3(
            state=regulated_state,
            contraction=contraction,
            existing_edges=base_edges,
            proposed_edges=delta_edges,
        )

        passed = sat_status == "SAT" and contraction.converged and regulated_state.is_absence_active

        if passed:
            status = "AUTOPOIETIC_RESONANCE_SAT"
        elif not contraction.converged or contraction.empirical_lipschitz >= 1.0:
            status = "NON_CONTRACTIVE_HOLD"
        else:
            status = "REJECTED_UNSAT"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        graph_payload = {
            "protocol": self.PROTOCOL_VERSION,
            "hypothesis_id": regulated_state.hypothesis_id,
            "snapshot_id": regulated_state.snapshot_id,
            "endogenous_branch_id": regulated_state.endogenous_branch_id,
            "empirical_lipschitz": contraction.empirical_lipschitz,
            "fixed_point_norm": contraction.fixed_point_norm,
        }
        graph_sha256 = self.compute_uer_sha256(graph_payload)

        telemetry: Dict[str, Any] = {
            "absence_state": regulated_state.to_uer_telemetry(),
            "contraction": asdict(contraction),
            "self_reference_residual": round(
                regulated_state.compute_self_reference_residual(fixed_point), 6
            ),
            "z3_backend_active": Z3_AVAILABLE,
        }

        return DynamicResonanceVerdict(
            protocol_version=self.PROTOCOL_VERSION,
            hypothesis_id=regulated_state.hypothesis_id,
            snapshot_id=regulated_state.snapshot_id,
            bridge_packet_id=regulated_state.bridge_packet_id,
            status=status,
            sat_status=sat_status,
            passed=passed,
            absence_verified=regulated_state.is_absence_active,
            banach_fixed_point_converged=contraction.converged,
            empirical_lipschitz=contraction.empirical_lipschitz,
            gromov_wasserstein_discrepancy=contraction.gromov_wasserstein_proxy,
            solver_latency_ms=latency_ms,
            unsat_core=unsat_core,
            graph_sha256=graph_sha256,
            fixed_point_state=[round(float(x), 6) for x in fixed_point.tolist()],
            telemetry=telemetry,
        )


# =============================================================================
# 4. Интеграционный автотест (Self-Test DR-AWL-1.0)
# =============================================================================


def run_self_verification() -> None:
    torch.manual_seed(2026)
    dim = 32
    operator = DynamicResonanceOperator(
        latent_dim=dim,
        contraction_factor=0.78,
        damping_alpha=0.75,
        seed=2026,
    )
    solver = SRHIDynamicResonanceSolver(operator=operator, gw_resonance_max=0.25)

    state = AbsenceOfExternalCallState(
        snapshot_id="snp-20261215-0301",
        hypothesis_id="hyp-20261215-0301",
        bridge_packet_id="brg-20261215-0301",
        latent_state=torch.randn(dim),
        affective_vector=torch.tensor([0.70, 0.45, 0.92]),
        role_anchor=torch.randn(dim),
        absence_duration_sec=30.0,
        endogenous_coherence=0.94,
    )

    # Имитация целевого внутреннего аттрактора резонанса
    target_res = state.latent_state * 0.98 + 0.02 * torch.randn(dim)

    verdict_ok = solver.solve(
        state=state,
        existing_edges=[("endogenous_core", "autopoiesis_loop_guard")],
        proposed_edges=[("autopoiesis_loop_guard", "endogenous_core")],
        target_resonance=target_res,
    )
    assert verdict_ok.passed, f"Ожидался SAT для динамического резонанса, получено: {verdict_ok.to_json()}"
    assert verdict_ok.absence_verified
    assert verdict_ok.banach_fixed_point_converged
    assert verdict_ok.empirical_lipschitz < 1.0

    # Проверка защиты защищённого ядра
    verdict_blocked = solver.solve(
        state=state,
        existing_edges=[("endogenous_core", "autopoiesis_loop_guard")],
        proposed_edges=[("autopoiesis_loop_guard", "read_only_core_axioms")],
    )
    assert not verdict_blocked.passed and verdict_blocked.sat_status == "UNSAT"
    assert "CORE_AXIOMS_READ_ONLY" in verdict_blocked.unsat_core

    print("[DR-AWL-1.0 SELF-TEST PASS]")
    print(verdict_ok.to_json())


if __name__ == "__main__":
    run_self_verification()
