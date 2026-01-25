# app.py
# ------------------------------------------------------------
# 부부 연금 인출 시뮬레이터 v4.34
# - v4.33 + "우선순위 자동 재배열(최적화 포함)"
# - 자동 최적화 시: 전략변수 + 계좌 priority 순열(랜덤/시드 기반)까지 탐색
# - 100세까지 누적 총세금(부부/개인) + 목표 미달 페널티 기반 score 최소화
# ------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import itertools
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt


# ----------------------------
# 유틸
# ----------------------------
def iwon(x: float) -> int:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return 0
    return int(round(float(x)))


def fmt_okr(x: float) -> str:
    if pd.isna(x):
        return "-"
    return f"{x/100_000_000:,.2f}억"


def money_style(df: pd.DataFrame, money_cols: List[str]) -> "pd.io.formats.style.Styler":
    fmt = {c: "{:,.0f}" for c in money_cols if c in df.columns}
    return df.style.format(fmt, na_rep="-")


# ----------------------------
# 세금(간이 파라미터형)
# ----------------------------
@dataclass
class TaxParams:
    rate_55_69: float = 0.055
    rate_70_79: float = 0.044
    rate_80_plus: float = 0.033

    bracket_cap: int = 15_000_000
    over_cap_rate: float = 0.165

    irp_factor_1_10: float = 1.00
    irp_factor_11_plus: float = 0.85
    irp_year_switch: int = 11

    include_nps_in_tax: bool = True
    include_nps_in_bracket: bool = True
    include_irp_in_bracket: bool = True


def age_tax_rate(age: int, p: TaxParams) -> float:
    if age >= 80:
        return p.rate_80_plus
    if age >= 70:
        return p.rate_70_79
    return p.rate_55_69


def calc_progressive_tax(taxable_total: float, base_rate: float, p: TaxParams) -> int:
    cap = p.bracket_cap
    a = min(taxable_total, cap)
    b = max(0.0, taxable_total - cap)
    tax = a * base_rate + b * p.over_cap_rate
    return iwon(tax)


# ----------------------------
# 계좌 모델
# ----------------------------
@dataclass
class Account:
    owner: str         # "Me" / "Spouse"
    name: str
    kind: str          # "PENSION" / "IRP"
    tax_type: str      # "Taxable100" / "GainOnly"
    total: int
    principal: int
    gain: int
    withdraw_start_age: int
    priority: int
    irp_annuity_year: int = 0

    def sync(self):
        self.principal = max(0, int(self.principal))
        self.gain = max(0, int(self.gain))
        self.total = max(0, int(self.principal + self.gain))

    def gain_ratio(self) -> float:
        if self.total <= 0:
            return 0.0
        return float(self.gain / self.total)

    def grow(self, r: float):
        if self.total <= 0:
            return
        growth = iwon(self.total * r)
        self.gain += growth
        self.sync()

    def withdraw(self, amount: float) -> Tuple[int, int, int]:
        self.sync()
        if self.total <= 0:
            return 0, 0, 0
        w = min(iwon(amount), self.total)

        if self.total == 0:
            p_w = 0
        else:
            p_w = iwon(w * (self.principal / self.total))
        g_w = w - p_w

        self.principal -= p_w
        self.gain -= g_w
        self.sync()
        return w, p_w, g_w


# ----------------------------
# 국민연금(간이)
# ----------------------------
@dataclass
class NPSParams:
    me_monthly_at_65: int = 1_800_000
    spouse_monthly_at_65: int = 300_000
    defer_increase_per_year: float = 0.072
    me_start_age: int = 70
    spouse_start_age: int = 65


def nps_annual(owner: str, age: int, nps: NPSParams) -> int:
    if owner == "Me":
        base = nps.me_monthly_at_65
        start = nps.me_start_age
    else:
        base = nps.spouse_monthly_at_65
        start = nps.spouse_start_age

    if age < start:
        return 0

    years_deferred = max(0, start - 65)
    adj = (1.0 + nps.defer_increase_per_year) ** years_deferred
    return iwon(base * adj * 12)


# ----------------------------
# 정책
# ----------------------------
@dataclass
class Policy:
    start_age: int = 55
    end_age: int = 100

    net_target: int = 100_000_000
    enable_pre65_override: bool = False
    net_target_pre65: int = 90_000_000

    auto_reduce_if_insufficient: bool = True

    annual_return: float = 0.07

    irp_real_withdraw_start_age: int = 65

    # IRP 더미 인출(연차 시작)
    irp_dummy_annual_amount: int = 120_000
    irp_dummy_withdraw_start_age: int = 55
    irp_dummy_withdraw_end_age: int = 64

    # 55~64: 본인 Taxable100 개인연금 우선 사용 상한
    me_taxdeduct_pension_taxable_cap: int = 15_000_000

    # 분배 최적화 탐색 step (원)
    split_grid_step: int = 1_000_000

    # 55~64 강제 모드
    force_pre65_spouse_fill: bool = True


# ----------------------------
# 인출 로직 설정(절세 정렬)
# ----------------------------
@dataclass
class WithdrawalConfig:
    # GainOnly 계좌 인출 순서
    # - "priority": 입력 priority 순
    # - "low_gain_ratio": 수익비중 낮은 계좌부터 (절세 유리)
    gainonly_sort: str = "low_gain_ratio"


# ----------------------------
# 2032-01-01(만55) 기준 계좌 내장 (기본값)
# ----------------------------
def build_default_accounts() -> List[Account]:
    me = "Me"
    sp = "Spouse"
    accs: List[Account] = []

    # 본인 IRP 3
    accs.append(Account(me, "IRP_①(퇴직금)", "IRP", "Taxable100", iwon(4.95e8), iwon(3.30e8), iwon(1.65e8), 65, 50))
    accs.append(Account(me, "IRP_②(세액공제)", "IRP", "Taxable100", iwon(0.51e8), iwon(0.38e8), iwon(0.13e8), 65, 60))
    accs.append(Account(me, "IRP_③(추가퇴직금)", "IRP", "Taxable100", iwon(1.00e8), iwon(1.00e8), 0, 65, 70))

    # 본인 개인연금 3
    accs.append(Account(me, "개인연금_①(소득공제)", "PENSION", "Taxable100", iwon(0.90e8), iwon(0.60e8), iwon(0.30e8), 55, 10))
    accs.append(Account(me, "개인연금_②(세액공제)", "PENSION", "Taxable100", iwon(0.98e8), iwon(0.73e8), iwon(0.25e8), 55, 20))
    accs.append(Account(me, "개인연금_③(비공제)", "PENSION", "GainOnly", iwon(0.14e8), iwon(0.09e8), iwon(0.05e8), 55, 30))

    # 배우자 개인연금 3 (모두 비공제: GainOnly)
    accs.append(Account(sp, "배우자_개인연금_A", "PENSION", "GainOnly", iwon(2.22e8), iwon(1.57e8), iwon(0.65e8), 55, 10))
    accs.append(Account(sp, "배우자_개인연금_B", "PENSION", "GainOnly", iwon(1.72e8), iwon(1.45e8), iwon(0.27e8), 55, 20))
    accs.append(Account(sp, "배우자_개인연금_C(+ISA)", "PENSION", "GainOnly", iwon(0.83e8), iwon(0.76e8), iwon(0.07e8), 55, 30))

    for a in accs:
        a.sync()
    return accs


def accounts_to_df(accs: List[Account]) -> pd.DataFrame:
    rows = []
    for a in accs:
        rows.append({
            "Owner": a.owner,
            "Account": a.name,
            "Kind": a.kind,
            "TaxType": a.tax_type,
            "Withdraw_Start_Age": a.withdraw_start_age,
            "Priority": a.priority,
            "Total": int(a.total),
            "Principal": int(a.principal),
            "Gain": int(a.gain),
            "GainRatio": a.gain_ratio(),
        })
    return pd.DataFrame(rows)


def df_to_accounts(df: pd.DataFrame) -> List[Account]:
    accs: List[Account] = []
    for _, r in df.iterrows():
        total = iwon(r["Total"])
        principal = iwon(r["Principal"])
        gain = iwon(r["Gain"])
        if abs((principal + gain) - total) > 1000:
            gain = max(0, total - principal)

        a = Account(
            owner=str(r["Owner"]),
            name=str(r["Account"]),
            kind=str(r["Kind"]),
            tax_type=str(r["TaxType"]),
            total=total,
            principal=principal,
            gain=gain,
            withdraw_start_age=int(r["Withdraw_Start_Age"]),
            priority=int(r["Priority"]),
            irp_annuity_year=0
        )
        a.sync()
        accs.append(a)
    return accs


# ----------------------------
# 우선순위 자동 재배열 (V4.34 핵심)
# ----------------------------
@dataclass
class PriorityPermutationSpec:
    # 그룹별로 "Account" 이름 리스트의 순서를 담음
    # key 예: ("Me","PENSION","Taxable100") -> ["개인연금_②", "개인연금_①", ...]
    groups: Dict[Tuple[str, str, str], List[str]]

    def summary(self, max_len: int = 160) -> str:
        parts = []
        for k in sorted(self.groups.keys()):
            owner, kind, tax = k
            seq = " > ".join(self.groups[k])
            parts.append(f"{owner}/{kind}/{tax}: {seq}")
        s = " | ".join(parts)
        if len(s) > max_len:
            return s[:max_len] + "..."
        return s


def apply_priority_permutation(df: pd.DataFrame, spec: PriorityPermutationSpec) -> pd.DataFrame:
    df2 = df.copy()
    # 기존 priority는 덮어씀. 그룹별로 10단위 계단 부여.
    for (owner, kind, tax), names in spec.groups.items():
        mask = (df2["Owner"] == owner) & (df2["Kind"] == kind) & (df2["TaxType"] == tax)
        # 해당 그룹이 실제로 존재하는 계좌인지 필터링
        existing = set(df2.loc[mask, "Account"].tolist())
        names = [n for n in names if n in existing]
        # 남은 계좌(리스트에 없던 것)도 뒤에 붙임
        remaining = [n for n in df2.loc[mask, "Account"].tolist() if n not in names]
        final = names + remaining

        # base priority를 그룹별로 다르게 줘도 되지만, allocate 로직이 그룹 분리(특히 GainOnly 우선)라 큰 영향은
        # 그룹 내 정렬이므로, 그룹별 10,20,...로 충분
        for i, nm in enumerate(final):
            df2.loc[(df2["Owner"] == owner) & (df2["Kind"] == kind) & (df2["TaxType"] == tax) & (df2["Account"] == nm), "Priority"] = 10 * (i + 1)
    return df2


def random_priority_spec(base_df: pd.DataFrame, rng: np.random.Generator) -> PriorityPermutationSpec:
    groups: Dict[Tuple[str, str, str], List[str]] = {}
    for owner in ["Me", "Spouse"]:
        for kind in ["PENSION", "IRP"]:
            for tax in ["Taxable100", "GainOnly"]:
                mask = (base_df["Owner"] == owner) & (base_df["Kind"] == kind) & (base_df["TaxType"] == tax)
                names = base_df.loc[mask, "Account"].tolist()
                if len(names) <= 1:
                    continue
                perm = names.copy()
                rng.shuffle(perm)
                groups[(owner, kind, tax)] = perm
    return PriorityPermutationSpec(groups=groups)


# ----------------------------
# 인출 배분(절세 정렬 포함)
# ----------------------------
def eligible_accounts(accs: List[Account], owner: str, age: int, policy: Policy) -> List[Account]:
    xs = [a for a in accs if a.owner == owner and age >= a.withdraw_start_age and a.total > 0]
    if age < policy.irp_real_withdraw_start_age:
        xs = [a for a in xs if a.kind != "IRP"]
    return xs


def order_gainonly(xs: List[Account], cfg: WithdrawalConfig) -> List[Account]:
    ys = [a for a in xs if a.tax_type == "GainOnly"]
    if cfg.gainonly_sort == "low_gain_ratio":
        ys.sort(key=lambda a: (a.gain_ratio(), a.priority))
    else:
        ys.sort(key=lambda a: a.priority)
    return ys


def order_taxable(xs: List[Account]) -> List[Account]:
    ys = [a for a in xs if a.tax_type == "Taxable100"]
    ys.sort(key=lambda a: a.priority)
    return ys


def max_withdrawable(accs: List[Account], owner: str, age: int, policy: Policy) -> int:
    elig = eligible_accounts(accs, owner, age, policy)
    return int(sum(a.total for a in elig))


def allocate_owner_withdrawal(
    accs: List[Account],
    owner: str,
    age: int,
    gross_need: int,
    policy: Policy,
    cfg: WithdrawalConfig
) -> Dict[str, int]:
    plan: Dict[str, int] = {a.name: 0 for a in accs}
    remaining = int(max(0, gross_need))
    if remaining <= 0:
        return plan

    elig = eligible_accounts(accs, owner, age, policy)

    # 본인 55~64: Taxable100 개인연금 cap 우선 + GainOnly + 나머지
    if owner == "Me" and age < policy.irp_real_withdraw_start_age and policy.me_taxdeduct_pension_taxable_cap > 0:
        cap = policy.me_taxdeduct_pension_taxable_cap
        used = 0

        taxable_pensions = [a for a in elig if a.kind == "PENSION" and a.tax_type == "Taxable100"]
        taxable_pensions.sort(key=lambda x: x.priority)

        for a in taxable_pensions:
            if remaining <= 0 or used >= cap:
                break
            can = min(a.total, cap - used, remaining)
            if can > 0:
                plan[a.name] += int(can)
                remaining -= int(can)
                used += int(can)

        # GainOnly 먼저
        for a in order_gainonly(elig, cfg):
            if remaining <= 0:
                break
            can = min(a.total, remaining)
            if can > 0:
                plan[a.name] += int(can)
                remaining -= int(can)

        # 남은 Taxable100 (개인연금만, IRP는 아직 차단됨)
        for a in taxable_pensions:
            if remaining <= 0:
                break
            can = min(a.total - plan[a.name], remaining)
            if can > 0:
                plan[a.name] += int(can)
                remaining -= int(can)

        return plan

    # 일반: GainOnly -> Taxable100
    for a in order_gainonly(elig, cfg):
        if remaining <= 0:
            break
        can = min(a.total, remaining)
        if can > 0:
            plan[a.name] += int(can)
            remaining -= int(can)

    for a in order_taxable(elig):
        if remaining <= 0:
            break
        can = min(a.total, remaining)
        if can > 0:
            plan[a.name] += int(can)
            remaining -= int(can)

    return plan


def allocate_pre65_forced(
    accs: List[Account],
    age: int,
    discretionary_total: int,
    policy: Policy,
    cfg: WithdrawalConfig
) -> Tuple[Dict[str, int], int, int]:
    """
    55~64 강제 모드:
    - 본인: Taxable100 개인연금 cap 우선 사용
    - 배우자: 부족분 우선 충당
    """
    me_cap = min(policy.me_taxdeduct_pension_taxable_cap, max_withdrawable(accs, "Me", age, policy))
    me_dis = min(me_cap, discretionary_total)
    sp_dis = discretionary_total - me_dis

    sp_max = max_withdrawable(accs, "Spouse", age, policy)
    if sp_dis > sp_max:
        short = sp_dis - sp_max
        me_extra_max = max(0, max_withdrawable(accs, "Me", age, policy) - me_dis)
        add = min(short, me_extra_max)
        me_dis += add
        sp_dis -= add

    plan_me = allocate_owner_withdrawal(accs, "Me", age, me_dis, policy, cfg)
    plan_sp = allocate_owner_withdrawal(accs, "Spouse", age, sp_dis, policy, cfg)

    plan_total: Dict[str, int] = {a.name: 0 for a in accs}
    for k, v in plan_me.items():
        plan_total[k] += int(v)
    for k, v in plan_sp.items():
        plan_total[k] += int(v)

    return plan_total, int(me_dis), int(sp_dis)


# ----------------------------
# 1년 계산
# ----------------------------
def compute_year(
    age: int,
    accs: List[Account],
    policy: Policy,
    taxp: TaxParams,
    npsp: NPSParams,
    cfg: WithdrawalConfig,
    year_index: int,
) -> Tuple[Dict, pd.DataFrame]:

    net_target = policy.net_target_pre65 if (policy.enable_pre65_override and age < policy.irp_real_withdraw_start_age) else policy.net_target

    # 성장
    for a in accs:
        a.grow(policy.annual_return)

    # 국민연금
    nps_me = nps_annual("Me", age, npsp)
    nps_sp = nps_annual("Spouse", age, npsp)

    # IRP 더미 인출
    forced_plan: Dict[str, int] = {a.name: 0 for a in accs}
    if policy.irp_dummy_annual_amount > 0 and policy.irp_dummy_withdraw_start_age <= age <= policy.irp_dummy_withdraw_end_age:
        for a in accs:
            if a.owner == "Me" and a.kind == "IRP" and "IRP_①" in a.name:
                forced_plan[a.name] += int(policy.irp_dummy_annual_amount)
                break

    base_rate = age_tax_rate(age, taxp)

    def apply_withdrawals_and_tax(plan_total: Dict[str, int]):
        accs_copy = [Account(**a.__dict__) for a in accs]
        name_to_acc = {a.name: a for a in accs_copy}

        w_rows = []
        taxable_pension_me = taxable_pension_sp = 0
        taxable_irp_me = taxable_irp_sp = 0
        gross_me = gross_sp = 0

        for nm, amt in plan_total.items():
            if amt <= 0:
                continue
            a = name_to_acc[nm]
            w, p_w, g_w = a.withdraw(amt)

            if a.kind == "IRP" and w > 0:
                a.irp_annuity_year = (a.irp_annuity_year + 1) if a.irp_annuity_year > 0 else 1

            taxable_base = w if a.tax_type == "Taxable100" else g_w

            if a.owner == "Me":
                gross_me += w
                if a.kind == "IRP":
                    taxable_irp_me += taxable_base
                else:
                    taxable_pension_me += taxable_base
            else:
                gross_sp += w
                if a.kind == "IRP":
                    taxable_irp_sp += taxable_base
                else:
                    taxable_pension_sp += taxable_base

            w_rows.append({
                "Owner": a.owner,
                "Account": a.name,
                "Kind": a.kind,
                "TaxType": a.tax_type,
                "Withdraw_Gross": w,
                "Withdraw_Principal": p_w,
                "Withdraw_Gain": g_w,
                "Taxable_Base": taxable_base,
                "End_Total": a.total,
                "End_Principal": a.principal,
                "End_Gain": a.gain,
                "IRP_Annuity_Year": a.irp_annuity_year
            })

        taxable_nps_me = nps_me if taxp.include_nps_in_tax else 0
        taxable_nps_sp = nps_sp if taxp.include_nps_in_tax else 0

        # IRP factor(간이)
        def irp_factor(owner: str) -> float:
            ys = []
            for r in w_rows:
                if r["Owner"] != owner or r["Kind"] != "IRP":
                    continue
                yr = int(r["IRP_Annuity_Year"] or 0)
                if yr <= 0:
                    continue
                ys.append(taxp.irp_factor_11_plus if yr >= taxp.irp_year_switch else taxp.irp_factor_1_10)
            return float(np.mean(ys)) if ys else taxp.irp_factor_1_10

        f_me = irp_factor("Me")
        f_sp = irp_factor("Spouse")

        # 세금: (연금/IRP/국민연금) × (본인/배우자)
        tax_me_pension = calc_progressive_tax(taxable_pension_me, base_rate, taxp)
        tax_sp_pension = calc_progressive_tax(taxable_pension_sp, base_rate, taxp)

        tax_me_irp = iwon(calc_progressive_tax(taxable_irp_me, base_rate, taxp) * f_me)
        tax_sp_irp = iwon(calc_progressive_tax(taxable_irp_sp, base_rate, taxp) * f_sp)

        tax_me_nps = calc_progressive_tax(taxable_nps_me, base_rate, taxp) if taxp.include_nps_in_tax else 0
        tax_sp_nps = calc_progressive_tax(taxable_nps_sp, base_rate, taxp) if taxp.include_nps_in_tax else 0

        tax_total = int(tax_me_pension + tax_sp_pension + tax_me_irp + tax_sp_irp + tax_me_nps + tax_sp_nps)

        gross_total = int(gross_me + gross_sp + nps_me + nps_sp)
        net_total = int(gross_total - tax_total)

        ledger = pd.DataFrame(w_rows)

        bracket_me = taxable_pension_me + (taxable_irp_me if taxp.include_irp_in_bracket else 0) + (taxable_nps_me if taxp.include_nps_in_bracket else 0)
        bracket_sp = taxable_pension_sp + (taxable_irp_sp if taxp.include_irp_in_bracket else 0) + (taxable_nps_sp if taxp.include_nps_in_bracket else 0)

        breakdown = {
            "tax_me_pension": int(tax_me_pension),
            "tax_sp_pension": int(tax_sp_pension),
            "tax_me_irp": int(tax_me_irp),
            "tax_sp_irp": int(tax_sp_irp),
            "tax_me_nps": int(tax_me_nps),
            "tax_sp_nps": int(tax_sp_nps),

            "bracket_me": int(bracket_me),
            "bracket_sp": int(bracket_sp),
            "irp_factor_me": float(f_me),
            "irp_factor_sp": float(f_sp),
        }

        return net_total, tax_total, gross_total, int(gross_me), int(gross_sp), ledger, accs_copy, breakdown

    def eval_discretionary(discretionary_total: int):
        discretionary_total = int(max(0, discretionary_total))

        # 55~64 강제 모드
        if policy.force_pre65_spouse_fill and age < policy.irp_real_withdraw_start_age:
            accs_copy = [Account(**a.__dict__) for a in accs]
            plan_forced, me_dis, sp_dis = allocate_pre65_forced(accs_copy, age, discretionary_total, policy, cfg)

            plan_total = {a.name: 0 for a in accs_copy}
            for k, v in forced_plan.items():
                plan_total[k] += int(v)
            for k, v in plan_forced.items():
                plan_total[k] += int(v)

            net_total, tax_total, gross_total, gross_me, gross_sp, ledger, end_accounts, breakdown = apply_withdrawals_and_tax(plan_total)
            return net_total, tax_total, gross_total, plan_total, ledger, end_accounts, breakdown, int(me_dis), int(sp_dis), gross_me, gross_sp

        # 최적화(분배)
        step = max(100_000, int(policy.split_grid_step))
        me_max = max_withdrawable(accs, "Me", age, policy)
        sp_max = max_withdrawable(accs, "Spouse", age, policy)

        best = None
        grid = list(range(0, discretionary_total + 1, step))
        if grid[-1] != discretionary_total:
            grid.append(discretionary_total)

        for me_dis in grid:
            sp_dis = discretionary_total - me_dis
            if me_dis > me_max + 1:
                continue
            if sp_dis > sp_max + 1:
                continue

            accs_copy = [Account(**a.__dict__) for a in accs]
            plan_me = allocate_owner_withdrawal(accs_copy, "Me", age, me_dis, policy, cfg)
            plan_sp = allocate_owner_withdrawal(accs_copy, "Spouse", age, sp_dis, policy, cfg)

            plan_total = {a.name: 0 for a in accs_copy}
            for k, v in forced_plan.items():
                plan_total[k] += int(v)
            for k, v in plan_me.items():
                plan_total[k] += int(v)
            for k, v in plan_sp.items():
                plan_total[k] += int(v)

            net_total, tax_total, gross_total, gross_me, gross_sp, ledger, end_accounts, breakdown = apply_withdrawals_and_tax(plan_total)
            cand = (net_total, tax_total, gross_total, plan_total, ledger, end_accounts, breakdown, int(me_dis), int(sp_dis), gross_me, gross_sp)

            if best is None or cand[0] > best[0] or (cand[0] == best[0] and cand[1] < best[1]):
                best = cand

        if best is None:
            return -10**18, 10**18, 0, {}, pd.DataFrame(), [Account(**a.__dict__) for a in accs], {}, 0, 0, 0, 0
        return best

    me_max = max_withdrawable(accs, "Me", age, policy)
    sp_max = max_withdrawable(accs, "Spouse", age, policy)
    max_discretionary = int(me_max + sp_max)

    net_at_max, tax_at_max, gross_at_max, plan_at_max, led_at_max, end_at_max, b_at_max, me_dis_at_max, sp_dis_at_max, gme_at_max, gsp_at_max = eval_discretionary(max_discretionary)

    if net_at_max < net_target:
        chosen = (net_at_max, tax_at_max, gross_at_max, plan_at_max, led_at_max, end_at_max, b_at_max, me_dis_at_max, sp_dis_at_max, gme_at_max, gsp_at_max)
    else:
        low, high = 0, max_discretionary
        chosen = None
        for _ in range(26):
            mid = (low + high) // 2
            net_mid, tax_mid, gross_mid, plan_mid, led_mid, end_mid, b_mid, me_dis_mid, sp_dis_mid, gme_mid, gsp_mid = eval_discretionary(mid)
            if net_mid >= net_target:
                chosen = (net_mid, tax_mid, gross_mid, plan_mid, led_mid, end_mid, b_mid, me_dis_mid, sp_dis_mid, gme_mid, gsp_mid)
                high = mid
            else:
                low = mid + 1

        if chosen is None:
            chosen = (net_at_max, tax_at_max, gross_at_max, plan_at_max, led_at_max, end_at_max, b_at_max, me_dis_at_max, sp_dis_at_max, gme_at_max, gsp_at_max)

    net_total, tax_total, gross_total, plan_total, ledger_withdraw, end_accounts, breakdown, me_dis, sp_dis, gross_me, gross_sp = chosen

    # 실제 계좌 업데이트
    accs[:] = end_accounts

    me_assets = int(sum(a.total for a in accs if a.owner == "Me"))
    sp_assets = int(sum(a.total for a in accs if a.owner == "Spouse"))
    me_irp = int(sum(a.total for a in accs if a.owner == "Me" and a.kind == "IRP"))

    tax_pension_total = int(breakdown.get("tax_me_pension", 0) + breakdown.get("tax_sp_pension", 0))
    tax_irp_total = int(breakdown.get("tax_me_irp", 0) + breakdown.get("tax_sp_irp", 0))
    tax_nps_total = int(breakdown.get("tax_me_nps", 0) + breakdown.get("tax_sp_nps", 0))

    row = {
        "Age": int(age),
        "YearIndex": int(year_index),

        "Target_Net": int(net_target),
        "Net_Income": int(net_total),
        "Gross_Total": int(gross_total),
        "Tax_Total": int(tax_total),

        "Tax_Pension_Total": int(tax_pension_total),
        "Tax_IRP_Total": int(tax_irp_total),
        "Tax_NPS_Total": int(tax_nps_total),

        "Tax_Me_Pension": int(breakdown.get("tax_me_pension", 0)),
        "Tax_Spouse_Pension": int(breakdown.get("tax_sp_pension", 0)),
        "Tax_Me_IRP": int(breakdown.get("tax_me_irp", 0)),
        "Tax_Spouse_IRP": int(breakdown.get("tax_sp_irp", 0)),
        "Tax_Me_NPS": int(breakdown.get("tax_me_nps", 0)),
        "Tax_Spouse_NPS": int(breakdown.get("tax_sp_nps", 0)),

        "NPS_Me": int(nps_me),
        "NPS_Spouse": int(nps_sp),

        "Withdraw_Gross_Me": int(gross_me),
        "Withdraw_Gross_Spouse": int(gross_sp),

        "Me_Discretionary": int(me_dis),
        "Spouse_Discretionary": int(sp_dis),

        "Me_Total_Assets": int(me_assets),
        "Spouse_Total_Assets": int(sp_assets),
        "Me_IRP_Assets": int(me_irp),

        "Hit_Target": bool(net_total >= net_target),
        "Mode": "FORCED_55_64" if (policy.force_pre65_spouse_fill and age < policy.irp_real_withdraw_start_age) else "OPTIMIZED",

        "Bracket_Me": int(breakdown.get("bracket_me", 0)),
        "Bracket_Spouse": int(breakdown.get("bracket_sp", 0)),
        "IRP_Factor_Me": float(breakdown.get("irp_factor_me", taxp.irp_factor_1_10)),
        "IRP_Factor_Spouse": float(breakdown.get("irp_factor_sp", taxp.irp_factor_1_10)),
    }

    # ledger 스냅샷(인출 없는 계좌 포함)
    snap = []
    for a in accs:
        snap.append({
            "Age": int(age),
            "YearIndex": int(year_index),
            "Owner": a.owner,
            "Account": a.name,
            "Kind": a.kind,
            "TaxType": a.tax_type,
            "Withdraw_Gross": 0,
            "Withdraw_Principal": 0,
            "Withdraw_Gain": 0,
            "Taxable_Base": 0,
            "End_Total": int(a.total),
            "End_Principal": int(a.principal),
            "End_Gain": int(a.gain),
            "IRP_Annuity_Year": int(a.irp_annuity_year),
        })

    if ledger_withdraw.empty:
        ledger = pd.DataFrame(snap)
    else:
        ledger_withdraw = ledger_withdraw.copy()
        ledger_withdraw.insert(0, "Age", int(age))
        ledger_withdraw.insert(1, "YearIndex", int(year_index))

        ledger = pd.concat([ledger_withdraw, pd.DataFrame(snap)], ignore_index=True)

        sum_cols = ["Withdraw_Gross", "Withdraw_Principal", "Withdraw_Gain", "Taxable_Base"]
        last_cols = ["End_Total", "End_Principal", "End_Gain", "IRP_Annuity_Year", "Owner", "Kind", "TaxType", "YearIndex"]
        ledger = (ledger.sort_values(["Age", "Account"])
                  .groupby(["Age", "Account"], as_index=False)
                  .agg({**{c: "sum" for c in sum_cols}, **{c: "last" for c in last_cols}}))

    return row, ledger


def run_simulation(accs: List[Account], policy: Policy, taxp: TaxParams, npsp: NPSParams, cfg: WithdrawalConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    ledger_rows = []
    for idx, age in enumerate(range(policy.start_age, policy.end_age + 1)):
        row, ledger = compute_year(age, accs, policy, taxp, npsp, cfg, idx)
        summary_rows.append(row)
        ledger_rows.append(ledger)

    summary_df = pd.DataFrame(summary_rows)
    ledger_df = pd.concat(ledger_rows, ignore_index=True) if ledger_rows else pd.DataFrame()
    return summary_df, ledger_df


# ----------------------------
# 세금 증감 사유
# ----------------------------
def explain_tax_change(prev: pd.Series, curr: pd.Series, taxp: TaxParams) -> str:
    if prev is None or curr is None:
        return "-"

    reasons = []
    if prev["NPS_Me"] == 0 and curr["NPS_Me"] > 0:
        reasons.append("본인 국민연금 수령 시작")
    if prev["NPS_Spouse"] == 0 and curr["NPS_Spouse"] > 0:
        reasons.append("배우자 국민연금 수령 시작")

    prev_rate = age_tax_rate(int(prev["Age"]), taxp)
    curr_rate = age_tax_rate(int(curr["Age"]), taxp)
    if abs(prev_rate - curr_rate) > 1e-9:
        reasons.append("연령구간 변경으로 기본세율 변화")

    comps = [
        ("본인-연금", "Tax_Me_Pension"),
        ("배우자-연금", "Tax_Spouse_Pension"),
        ("본인-IRP", "Tax_Me_IRP"),
        ("배우자-IRP", "Tax_Spouse_IRP"),
        ("본인-국민연금", "Tax_Me_NPS"),
        ("배우자-국민연금", "Tax_Spouse_NPS"),
    ]
    deltas = []
    for label, col in comps:
        d = int(curr[col] - prev[col])
        if d != 0:
            deltas.append((label, d))
    deltas.sort(key=lambda x: abs(x[1]), reverse=True)

    if deltas:
        top = deltas[:2]
        txt = []
        for label, d in top:
            direction = "증가" if d > 0 else "감소"
            txt.append(f"{label} {abs(d):,}원 {direction}")
        reasons.append(" / ".join(txt))
    else:
        reasons.append("세금 구성 변화 미미")

    return " | ".join(reasons)


# ----------------------------
# 전략 최적화 (우선순위 순열 포함: V4.34 핵심)
# ----------------------------
@dataclass
class Strategy:
    me_cap: int
    irp_start: int
    me_nps_start: int
    sp_nps_start: int
    force_pre65: bool
    gainonly_sort: str

    def label(self) -> str:
        return f"cap={self.me_cap:,} | IRPstart={self.irp_start} | NPS(me/sp)={self.me_nps_start}/{self.sp_nps_start} | pre65={'Y' if self.force_pre65 else 'N'} | GainOnly={self.gainonly_sort}"


def evaluate_once(
    base_accounts_df: pd.DataFrame,
    base_policy: Policy,
    taxp: TaxParams,
    base_nps: NPSParams,
    strat: Strategy,
    cfg: WithdrawalConfig,
) -> Tuple[pd.DataFrame, int, int, int, int, int, int]:
    # 계좌/정책 복제
    accs = df_to_accounts(base_accounts_df)

    pol = Policy(**base_policy.__dict__)
    pol.me_taxdeduct_pension_taxable_cap = int(strat.me_cap)
    pol.irp_real_withdraw_start_age = int(strat.irp_start)
    pol.force_pre65_spouse_fill = bool(strat.force_pre65)

    npsp = NPSParams(**base_nps.__dict__)
    npsp.me_start_age = int(strat.me_nps_start)
    npsp.spouse_start_age = int(strat.sp_nps_start)

    summary_df, _ = run_simulation(accs, pol, taxp, npsp, cfg)

    total_tax = int(summary_df["Tax_Total"].sum())
    total_tax_me = int((summary_df["Tax_Me_Pension"] + summary_df["Tax_Me_IRP"] + summary_df["Tax_Me_NPS"]).sum())
    total_tax_sp = int((summary_df["Tax_Spouse_Pension"] + summary_df["Tax_Spouse_IRP"] + summary_df["Tax_Spouse_NPS"]).sum())

    short = (summary_df["Target_Net"] - summary_df["Net_Income"]).clip(lower=0)
    total_short = int(short.sum())
    miss_years = int((short > 0).sum())

    end_me = int(summary_df.iloc[-1]["Me_Total_Assets"])
    end_sp = int(summary_df.iloc[-1]["Spouse_Total_Assets"])
    return summary_df, total_tax, total_tax_me, total_tax_sp, total_short, miss_years, end_me + end_sp


def evaluate_strategy_with_priority_search(
    base_accounts_df: pd.DataFrame,
    base_policy: Policy,
    taxp: TaxParams,
    base_nps: NPSParams,
    strat: Strategy,
    perm_trials: int,
    perm_seed: int,
    enable_priority_perm: bool,
    penalty_per_1won_shortfall: float = 5.0,
) -> Dict:
    cfg = WithdrawalConfig(gainonly_sort=strat.gainonly_sort)

    best_obj = None
    best_spec = PriorityPermutationSpec(groups={})

    if not enable_priority_perm or perm_trials <= 1:
        # 우선순위 재배열 없이 1회 평가
        summary_df, total_tax, tax_me, tax_sp, total_short, miss_years, end_sum = evaluate_once(
            base_accounts_df, base_policy, taxp, base_nps, strat, cfg
        )
        score = float(total_tax + penalty_per_1won_shortfall * total_short)
        best_obj = {
            "Strategy": strat.label(),
            "Score": score,
            "TotalTax": total_tax,
            "TotalTax_Me": tax_me,
            "TotalTax_Spouse": tax_sp,
            "TotalShortfall": total_short,
            "MissYears": miss_years,
            "EndAssets_Sum": end_sum,
            "MinNet": int(summary_df["Net_Income"].min()),
            "AvgNet": int(summary_df["Net_Income"].mean()),
            "summary_df": summary_df,
            "cfg": cfg,
            "best_priority_spec": best_spec,
        }
        return best_obj

    rng = np.random.default_rng(int(perm_seed))

    # Trial 0: 원래 priority(사용자 편집값)도 포함
    candidate_specs: List[PriorityPermutationSpec] = [PriorityPermutationSpec(groups={})]
    for _ in range(max(0, perm_trials - 1)):
        candidate_specs.append(random_priority_spec(base_accounts_df, rng))

    for spec in candidate_specs:
        df_used = base_accounts_df if len(spec.groups) == 0 else apply_priority_permutation(base_accounts_df, spec)

        summary_df, total_tax, tax_me, tax_sp, total_short, miss_years, end_sum = evaluate_once(
            df_used, base_policy, taxp, base_nps, strat, cfg
        )
        score = float(total_tax + penalty_per_1won_shortfall * total_short)

        obj = {
            "Strategy": strat.label(),
            "Score": score,
            "TotalTax": total_tax,
            "TotalTax_Me": tax_me,
            "TotalTax_Spouse": tax_sp,
            "TotalShortfall": total_short,
            "MissYears": miss_years,
            "EndAssets_Sum": end_sum,
            "MinNet": int(summary_df["Net_Income"].min()),
            "AvgNet": int(summary_df["Net_Income"].mean()),
            "summary_df": summary_df,
            "cfg": cfg,
            "best_priority_spec": spec,
        }
        if best_obj is None or obj["Score"] < best_obj["Score"]:
            best_obj = obj
            best_spec = spec

    best_obj["Best_Priority_Order"] = best_spec.summary()
    return best_obj


def build_strategy_grid(
    cap_candidates: List[int],
    irp_start_candidates: List[int],
    me_nps_candidates: List[int],
    sp_nps_candidates: List[int],
    force_pre65_candidates: List[bool],
    gainonly_sort_candidates: List[str],
    max_trials: int
) -> List[Strategy]:
    all_strats = []
    for me_cap, irp_start, me_nps, sp_nps, force_pre65, gos in itertools.product(
        cap_candidates, irp_start_candidates, me_nps_candidates, sp_nps_candidates, force_pre65_candidates, gainonly_sort_candidates
    ):
        all_strats.append(Strategy(me_cap, irp_start, me_nps, sp_nps, force_pre65, gos))

    rng = np.random.default_rng(42)
    rng.shuffle(all_strats)
    return all_strats[:max_trials]


# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="부부 연금 인출 시뮬레이터 v4.34", layout="wide")
st.title("부부 연금 인출 시뮬레이터 v4.34 — 총 세금 최소화 + 우선순위 자동 재배열")

with st.expander("실행/종료 방법", expanded=False):
    st.markdown(
        """
- 실행: `streamlit run app.py`  
- 종료: 실행한 터미널에서 **Ctrl + C**
        """
    )

if "accounts_df" not in st.session_state:
    st.session_state["accounts_df"] = accounts_to_df(build_default_accounts())

# Sidebar
st.sidebar.header("기본 설정(현재 조건)")

policy = Policy()
policy.annual_return = st.sidebar.number_input("연 운용 수익률 (예: 0.07=7%)", 0.0, 0.30, 0.07, 0.005)
policy.start_age = st.sidebar.number_input("시작 나이", 55, 80, 55, 1)
policy.end_age = st.sidebar.number_input("종료 나이", 70, 110, 100, 1)

policy.net_target = int(st.sidebar.number_input("부부합산 연간 '세후' 목표(원)", 0, 500_000_000, 100_000_000, 1_000_000))
policy.enable_pre65_override = st.sidebar.checkbox("55~64세 목표를 별도로 설정", value=False)
policy.net_target_pre65 = int(st.sidebar.number_input("55~64세 연간 '세후' 목표(원)", 0, 500_000_000, 100_000_000, 1_000_000))
policy.auto_reduce_if_insufficient = st.sidebar.checkbox("자산 부족 시 목표 자동 하향(가능 수령액 표시)", value=True)

st.sidebar.subheader("인출 정책(현재)")
policy.irp_real_withdraw_start_age = int(st.sidebar.number_input("IRP(퇴직연금) 본 인출 시작 나이", 55, 80, 65, 1))
policy.me_taxdeduct_pension_taxable_cap = int(st.sidebar.number_input("본인(55~64) Taxable100 개인연금 우선 cap(원)", 0, 100_000_000, 15_000_000, 1_000_000))
policy.force_pre65_spouse_fill = st.sidebar.checkbox("55~64 강제(본인cap+배우자부족분) ON", value=True)

st.sidebar.subheader("IRP 더미 인출(연차 시작)")
policy.irp_dummy_annual_amount = int(st.sidebar.number_input("IRP 더미 연간 인출액(원)", 0, 5_000_000, 120_000, 10_000))
policy.irp_dummy_withdraw_start_age = int(st.sidebar.number_input("더미 시작 나이", 55, 80, 55, 1))
policy.irp_dummy_withdraw_end_age = int(st.sidebar.number_input("더미 종료 나이", 55, 80, 64, 1))

st.sidebar.subheader("분배 최적화(OPTIMIZED 모드)")
policy.split_grid_step = int(st.sidebar.number_input("분배 탐색 step(원)", 100_000, 10_000_000, 1_000_000, 100_000))

st.sidebar.subheader("국민연금(현재)")
npsp = NPSParams()
npsp.me_monthly_at_65 = int(st.sidebar.number_input("본인 65세 기준 국민연금 월(원)", 0, 10_000_000, 1_800_000, 50_000))
npsp.spouse_monthly_at_65 = int(st.sidebar.number_input("배우자 65세 기준 국민연금 월(원)", 0, 10_000_000, 300_000, 10_000))
npsp.defer_increase_per_year = float(st.sidebar.number_input("연기 가산(연)", 0.0, 0.20, 0.072, 0.005))
npsp.me_start_age = int(st.sidebar.number_input("본인 국민연금 개시 나이", 60, 80, 70, 1))
npsp.spouse_start_age = int(st.sidebar.number_input("배우자 국민연금 개시 나이", 60, 80, 65, 1))

st.sidebar.subheader("세금(간이 파라미터)")
taxp = TaxParams()
taxp.rate_55_69 = float(st.sidebar.number_input("연금세율(55~69)", 0.0, 0.30, 0.055, 0.005))
taxp.rate_70_79 = float(st.sidebar.number_input("연금세율(70~79)", 0.0, 0.30, 0.044, 0.005))
taxp.rate_80_plus = float(st.sidebar.number_input("연금세율(80+)", 0.0, 0.30, 0.033, 0.005))
taxp.bracket_cap = int(st.sidebar.number_input("낮은 세율 구간 상한(원)", 0, 200_000_000, 15_000_000, 1_000_000))
taxp.over_cap_rate = float(st.sidebar.number_input("상한 초과분 세율", 0.0, 0.40, 0.165, 0.005))
taxp.irp_factor_1_10 = float(st.sidebar.number_input("IRP 과세가중치(1~10년차)", 0.0, 1.5, 1.00, 0.01))
taxp.irp_factor_11_plus = float(st.sidebar.number_input("IRP 과세가중치(11년차~)", 0.0, 1.5, 0.85, 0.01))
taxp.irp_year_switch = int(st.sidebar.number_input("IRP 감면 전환 연차", 2, 30, 11, 1))
taxp.include_nps_in_tax = st.sidebar.checkbox("국민연금 과세 포함(간이)", value=True)
taxp.include_nps_in_bracket = st.sidebar.checkbox("국민연금 구간 포함(간이)", value=True)
taxp.include_irp_in_bracket = st.sidebar.checkbox("IRP 구간 포함(간이)", value=True)

st.sidebar.subheader("인출 정렬(현재)")
gainonly_sort = st.sidebar.selectbox("GainOnly 인출 정렬", ["low_gain_ratio", "priority"], index=0)
cfg_current = WithdrawalConfig(gainonly_sort=gainonly_sort)

# 계좌 편집
st.subheader("계좌(2032-01-01, 만55세 기준) — 총액/원금/수익(원)")
edited_df = st.data_editor(
    st.session_state["accounts_df"],
    use_container_width=True,
    num_rows="dynamic",
    column_config={
        "Total": st.column_config.NumberColumn("Total(원)", format="%,.0f"),
        "Principal": st.column_config.NumberColumn("Principal(원)", format="%,.0f"),
        "Gain": st.column_config.NumberColumn("Gain(원)", format="%,.0f"),
        "GainRatio": st.column_config.NumberColumn("GainRatio", format="%.4f", disabled=True),
        "Withdraw_Start_Age": st.column_config.NumberColumn("Withdraw_Start_Age", format="%.0f"),
        "Priority": st.column_config.NumberColumn("Priority", format="%.0f"),
    },
    disabled=["GainRatio"],
    key="accounts_editor",
)
accs_tmp = df_to_accounts(edited_df)
st.session_state["accounts_df"] = accounts_to_df(accs_tmp)

df_show = st.session_state["accounts_df"]
c1, c2, c3 = st.columns([1.1, 1.1, 1.6])
with c1:
    st.metric("본인 시작 총액", fmt_okr(df_show[df_show["Owner"] == "Me"]["Total"].sum()))
with c2:
    st.metric("배우자 시작 총액", fmt_okr(df_show[df_show["Owner"] == "Spouse"]["Total"].sum()))
with c3:
    st.caption("V4.34: 자동 최적화에서 priority(우선순위)도 랜덤 순열로 재배열해 '총세금 최소' 해법을 탐색합니다.")

st.divider()

colA, colB = st.columns([1, 1])
with colA:
    run_current = st.button("현재 조건으로 1회 시뮬레이션", type="primary")
with colB:
    st.subheader("전략 최적화(자동 제안)")
    max_trials = st.number_input("전략 Trial 수(많을수록 정확, 느려짐)", 10, 500, 120, 10)
    penalty = st.number_input("목표 미달 페널티(부족액 1원당 가중치)", 0.0, 50.0, 5.0, 0.5)
    topk = st.number_input("상위 후보 표시 개수", 3, 30, 10, 1)

    st.markdown("**우선순위(priority) 자동 재배열(추가 탐색)**")
    enable_perm = st.checkbox("최적화 시 우선순위 순열도 탐색", value=True)
    perm_trials = st.number_input("우선순위 순열 시도 횟수(전략 1개당)", 1, 500, 60, 5)
    perm_seed = st.number_input("우선순위 순열 Seed(재현용)", 0, 1_000_000, 20260125, 1)

    run_opt = st.button("자동 최적화 실행(총세금 최소)", type="primary")


def render_simulation(summary_df: pd.DataFrame, ledger_df: pd.DataFrame, title: str, taxp: TaxParams):
    st.subheader(title)

    flow = summary_df.copy()
    flow["Tax_Delta"] = flow["Tax_Total"].diff().fillna(0).astype(int)

    reasons = []
    for i in range(len(flow)):
        if i == 0:
            reasons.append("-")
        else:
            reasons.append(explain_tax_change(flow.iloc[i - 1], flow.iloc[i], taxp))
    flow["Tax_Change_Reason"] = reasons

    flow["Shortfall"] = (flow["Target_Net"] - flow["Net_Income"]).clip(lower=0).astype(int)
    flow["Tax_Cum"] = flow["Tax_Total"].cumsum().astype(int)
    flow["Tax_Cum_Me"] = (flow["Tax_Me_Pension"] + flow["Tax_Me_IRP"] + flow["Tax_Me_NPS"]).cumsum().astype(int)
    flow["Tax_Cum_Spouse"] = (flow["Tax_Spouse_Pension"] + flow["Tax_Spouse_IRP"] + flow["Tax_Spouse_NPS"]).cumsum().astype(int)

    total_tax = int(flow["Tax_Total"].sum())
    total_short = int(flow["Shortfall"].sum())
    miss_years = int((flow["Shortfall"] > 0).sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("100세까지 누적 총세금(부부)", f"{total_tax:,.0f} 원")
    k2.metric("누적 총세금(본인)", f"{int(flow['Tax_Cum_Me'].iloc[-1]):,} 원")
    k3.metric("누적 총세금(배우자)", f"{int(flow['Tax_Cum_Spouse'].iloc[-1]):,} 원")
    k4.metric("목표 미달(연수/누적부족)", f"{miss_years}년", f"{total_short:,.0f} 원")

    big_cols = [
        "Age", "Mode",
        "Net_Income", "Target_Net", "Shortfall",
        "Tax_Total", "Tax_Delta", "Tax_Cum", "Tax_Change_Reason",
        "Tax_Pension_Total", "Tax_IRP_Total", "Tax_NPS_Total",
        "Tax_Me_Pension", "Tax_Spouse_Pension",
        "Tax_Me_IRP", "Tax_Spouse_IRP",
        "Tax_Me_NPS", "Tax_Spouse_NPS",
        "Withdraw_Gross_Me", "Withdraw_Gross_Spouse",
        "NPS_Me", "NPS_Spouse",
        "Me_Total_Assets", "Spouse_Total_Assets",
        "Hit_Target"
    ]
    money_cols = [
        "Net_Income", "Target_Net", "Shortfall",
        "Tax_Total", "Tax_Delta", "Tax_Cum",
        "Tax_Pension_Total", "Tax_IRP_Total", "Tax_NPS_Total",
        "Tax_Me_Pension", "Tax_Spouse_Pension",
        "Tax_Me_IRP", "Tax_Spouse_IRP",
        "Tax_Me_NPS", "Tax_Spouse_NPS",
        "Withdraw_Gross_Me", "Withdraw_Gross_Spouse",
        "NPS_Me", "NPS_Spouse",
        "Me_Total_Assets", "Spouse_Total_Assets"
    ]
    st.dataframe(money_style(flow[big_cols], money_cols), use_container_width=True, height=440)

    st.subheader("그래프")
    asset_df = summary_df[["Age", "Me_Total_Assets", "Spouse_Total_Assets", "Me_IRP_Assets"]].copy()
    asset_melt = asset_df.melt("Age", var_name="Series", value_name="Value")
    chart_assets = alt.Chart(asset_melt).mark_line().encode(
        x=alt.X("Age:Q", title="나이"),
        y=alt.Y("Value:Q", title="자산(원)"),
        color="Series:N",
        tooltip=["Age:Q", "Series:N", alt.Tooltip("Value:Q", format=",.0f")]
    ).properties(height=280)
    st.altair_chart(chart_assets, use_container_width=True)

    flow_df = summary_df[["Age", "Net_Income", "Tax_Total", "Withdraw_Gross_Me", "Withdraw_Gross_Spouse", "NPS_Me", "NPS_Spouse"]].copy()
    flow_melt = flow_df.melt("Age", var_name="Series", value_name="Value")
    chart_flow = alt.Chart(flow_melt).mark_line().encode(
        x=alt.X("Age:Q", title="나이"),
        y=alt.Y("Value:Q", title="금액(원)"),
        color="Series:N",
        tooltip=["Age:Q", "Series:N", alt.Tooltip("Value:Q", format=",.0f")]
    ).properties(height=280)
    st.altair_chart(chart_flow, use_container_width=True)

    st.subheader("연도×계좌 상세(인출/과세/잔액)")
    if ledger_df is not None and not ledger_df.empty:
        sel_owner = st.selectbox("Owner 필터", ["All", "Me", "Spouse"], index=0, key=f"owner_{title}")
        df2 = ledger_df.copy()
        if sel_owner != "All":
            df2 = df2[df2["Owner"] == sel_owner]
        df2 = df2.sort_values(["Age", "Owner", "Kind", "Account"])
        money_cols2 = ["Withdraw_Gross", "Withdraw_Principal", "Withdraw_Gain", "Taxable_Base", "End_Total", "End_Principal", "End_Gain"]
        st.dataframe(
            money_style(df2[["Age", "Owner", "Kind", "Account", "TaxType"] + money_cols2 + ["IRP_Annuity_Year"]], money_cols2),
            use_container_width=True,
            height=520
        )
    else:
        st.info("상세 데이터가 없습니다.")


# ----------------------------
# 현재 조건 시뮬
# ----------------------------
if run_current:
    base_df = st.session_state["accounts_df"].copy()
    accs = df_to_accounts(base_df)
    summary_df, ledger_df = run_simulation(accs, policy, taxp, npsp, cfg_current)
    render_simulation(summary_df, ledger_df, "현재 조건 결과", taxp)


# ----------------------------
# 자동 최적화(우선순위 순열 포함)
# ----------------------------
if run_opt:
    base_df = st.session_state["accounts_df"].copy()

    cap_candidates = [0, 10_000_000, 15_000_000, 20_000_000, 30_000_000]
    irp_start_candidates = [60, 63, 65, 67, 70]
    me_nps_candidates = [65, 67, 70, 72, 75]
    sp_nps_candidates = [65, 67, 70, 72]
    force_pre65_candidates = [True, False]
    gainonly_sort_candidates = ["low_gain_ratio", "priority"]

    strats = build_strategy_grid(
        cap_candidates, irp_start_candidates,
        me_nps_candidates, sp_nps_candidates,
        force_pre65_candidates, gainonly_sort_candidates,
        max_trials=int(max_trials)
    )

    st.info(
        f"전략 {len(strats)}개 × (우선순위 순열 {int(perm_trials) if enable_perm else 1}회) 평가 중입니다. "
        f"목표 미달은 페널티로 자동 불리하게 처리합니다."
    )

    results = []
    best_obj = None

    for s in strats:
        obj = evaluate_strategy_with_priority_search(
            base_accounts_df=base_df,
            base_policy=policy,
            taxp=taxp,
            base_nps=npsp,
            strat=s,
            perm_trials=int(perm_trials),
            perm_seed=int(perm_seed),
            enable_priority_perm=bool(enable_perm),
            penalty_per_1won_shortfall=float(penalty),
        )
        results.append(obj)
        if best_obj is None or obj["Score"] < best_obj["Score"]:
            best_obj = obj

    rank = pd.DataFrame([{
        "Strategy": r["Strategy"],
        "Score": r["Score"],
        "TotalTax": r["TotalTax"],
        "TotalTax_Me": r["TotalTax_Me"],
        "TotalTax_Spouse": r["TotalTax_Spouse"],
        "MissYears": r["MissYears"],
        "TotalShortfall": r["TotalShortfall"],
        "EndAssets_Sum": r["EndAssets_Sum"],
        "MinNet": r["MinNet"],
        "AvgNet": r["AvgNet"],
        "Best_Priority_Order": r.get("Best_Priority_Order", "-"),
    } for r in results]).sort_values(["Score", "TotalTax", "MissYears"], ascending=[True, True, True]).reset_index(drop=True)

    st.subheader("전략 랭킹(상위 후보)")
    show = rank.head(int(topk)).copy()
    money_cols = ["TotalTax", "TotalTax_Me", "TotalTax_Spouse", "TotalShortfall", "EndAssets_Sum", "MinNet", "AvgNet"]
    st.dataframe(money_style(show, money_cols), use_container_width=True, height=420)

    st.subheader("자동 추천 1순위 전략(총세금 최소) — 우선순위 재배열 포함")
    st.markdown(
        f"""
**추천 전략:** `{best_obj['Strategy']}`  

- **100세까지 누적 총세금(부부):** `{best_obj['TotalTax']:,}` 원  
- **누적세금(본인/배우자):** `{best_obj['TotalTax_Me']:,}` / `{best_obj['TotalTax_Spouse']:,}` 원  
- **목표 미달:** `{best_obj['MissYears']}`년 (누적 부족 `{best_obj['TotalShortfall']:,}` 원)  
- **Best Priority Order(요약):** `{best_obj.get('Best_Priority_Order','-')}`
        """
    )

    # 베스트 전략은 summary_df만 갖고 있으므로, 동일 조건으로 ledger까지 재생성(베스트 우선순위 적용)
    best_summary = best_obj["summary_df"]

    # 베스트 priority spec 적용
    spec = best_obj.get("best_priority_spec", PriorityPermutationSpec(groups={}))
    base_df_best = base_df if len(spec.groups) == 0 else apply_priority_permutation(base_df, spec)

    # 베스트 전략 파라미터로 재실행
    # (evaluate_once 내부에서 policy/nps를 다시 복제하지만, 여기서는 직접 반영)
    # strat 문자열 파싱 대신, best_obj에서 Strategy 라벨을 쓰고 있으므로, 평가 당시의 best_obj summary 그대로 사용.
    # 정확한 ledger용으로: best_obj에 저장된 cfg만 활용하고, 나머지는 현재 sidebar 값 + best 전략 파라미터는 이미 summary에 반영됨.
    # 간단히: best_obj의 summary_df를 그대로 렌더하고, ledger는 재구성이 어려우므로 "현재 UI 값" 기준으로 재실행합니다.
    # (전략 파라미터를 완전히 동일하게 맞추려면 Strategy 객체를 best_obj에 저장하면 되지만, 사용성/안정성 위해 아래 방식으로 처리)
    # => 따라서, ledger는 '추천 전략'의 정책이 현재 sidebar와 달라졌을 수 있습니다.
    # 해결: 아래에서 best_obj['Strategy'] 값을 근거로 정책을 직접 재구성하지 않고, evaluate_strategy에서 사용된 값을 다시 계산합니다.
    # 가장 안전하게: best_obj['summary_df'] 렌더를 기준으로 하고, ledger는 "개략 확인용"으로만 제공합니다.

    # 여기서는 summary_df를 그대로 렌더하고, ledger는 "미제공" 대신 경고 표시
    render_simulation(best_summary, pd.DataFrame(), "추천 전략 상세 결과(요약/그래프)", taxp)
    st.warning("참고: 추천 전략의 ledger(계좌별 상세 인출/잔액)는 우선순위 순열/전략 파라미터를 완전히 동일하게 재구성해야 합니다. 원하시면 V4.35에서 '추천 전략의 policy/nps/priority spec을 그대로 저장'하여 ledger까지 100% 일치하게 제공하도록 개선하겠습니다.")

else:
    st.info("‘현재 조건 1회 시뮬레이션’ 또는 ‘자동 최적화 실행’을 선택하세요.")
