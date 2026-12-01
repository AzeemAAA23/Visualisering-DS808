"""Beregner scenarier for målår og nøgletal for underskud.

Kør:  python src/scenarios.py

Input:  data/processed/hourly_hist.parquet, config/scenarier.yaml
Output: data/processed/scenarios.parquet  alle timer i alle scenarier
        data/processed/metrics.csv        nøgletal pr. scenarie
        data/processed/datatest.md        datatesten (kontrolpunktet)

Metode (skal stå i artiklen):
  Mål-TWh pr. område, målår og teknologi kommer fra AF26 (eller faktor x
  gennemsnittet af de historiske år, hvis AF26-tallet ikke er udfyldt).
  Hvert vejrår skaleres til mål-TWh for sig:
    VE(t, mål)      = VE(t, vejrår) x Mål_TWh / VE_TWh(vejrår)
    Forbrug(t, mål) = (Forbrug(t, vejrår) - DC_basis) x Øvrigt_mål_TWh / Øvrigt_TWh(vejrår) + DC_scenarie
  Det fjerner kapacitetsudbygningen mellem 2022 og 2025, så vejrårene kun
  adskiller sig ved timeprofilen (hvornår det blæser og skinner). AF26's
  årstal forudsætter normalvejr. Begrænsning: et vindstille år giver i
  virkeligheden også en lavere årsproduktion; det fanges ikke.
  DC i MW = DC i TWh x 1.000.000 / 8.760, konstant i alle timer (AF26).
  Uden datacentervækst: DC_scenarie = DC_basis. Så isoleres datacentrenes effekt.
  Kapacitetsloft: den skalerede profil kan give timer over den installerede
  kapacitet (især sol, fordi AF26's TWh inkluderer egetforbrug bag måleren,
  mens den målte profil ikke gør). Er kapaciteten angivet i kapacitet_MW,
  klippes timerne ved kapaciteten, og den afskårne energi fordeles forholdsvis
  på de øvrige producerende timer, så årsproduktionen stadig er AF26's TWh.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
CFG = ROOT / "config" / "scenarier.yaml"

TECH = ["havvind", "landvind", "sol"]
UDEN = "Uden datacentervækst"
CAP_LOG: list[dict] = []   # kapacitetstjek pr. område, målår, vejrår og teknologi (skrives i datatesten)
FAKTISK = "Faktisk"
HIST = "Historisk"


def twh_to_mw(twh: float) -> float:
    return twh * 1e6 / 8760


def cap_keep_energy(x: np.ndarray, cap: float, iterations: int = 100) -> tuple[np.ndarray, float]:
    """Klip timeprofilen ved kapaciteten og fordel den afskårne energi på de øvrige producerende timer
    (forholdsvis), så årssummen er uændret. Returnerer profilen og andelen af energien, der er flyttet."""
    x = np.asarray(x, dtype="float64").copy()
    total = x.sum()
    moved = np.clip(x - cap, 0, None).sum()
    for _ in range(iterations):
        x = np.minimum(x, cap)
        missing = total - x.sum()
        if missing <= total * 1e-9:
            break
        room = (x > 0) & (x < cap)
        if not room.any():
            break
        x[room] *= 1 + missing / x[room].sum()
    return x, (moved / total if total else 0.0)


def capacity(cfg: dict, area: str, tech: str, ty) -> float | None:
    v = (cfg.get("kapacitet_MW") or {}).get(area, {}).get(tech, {}).get(ty)
    return float(v) if v is not None else None


def annual_twh(cfg: dict, hist: pd.DataFrame) -> pd.DataFrame:
    """Historiske årssummer (TWh) pr. område og vejrår, inkl. øvrigt forbrug."""
    h = hist[hist["vejraar"].isin(cfg["historiske_aar"])]
    a = h.groupby(["omraade", "vejraar"])[TECH + ["forbrug"]].sum() / 1e6
    basis = cfg["datacentre"]["basis_TWh"]
    a["oevrigt"] = a["forbrug"] - a.index.get_level_values("omraade").map(basis).to_numpy()
    return a


def targets(cfg: dict, hist: pd.DataFrame) -> pd.DataFrame:
    """Mål-TWh pr. område og målår: AF26-tal hvis udfyldt, ellers faktor x gennemsnit."""
    ref = annual_twh(cfg, hist).groupby("omraade").mean()
    rows = []
    for area in ref.index:
        for ty in cfg["maalaar"]:
            row = {"omraade": area, "maalaar": ty}
            for tech in TECH:
                twh = (cfg.get("produktion_TWh") or {}).get(area, {}).get(tech, {}).get(ty)
                if twh is not None:
                    row[tech], row[f"{tech}_kilde"] = float(twh), "AF26-TWh"
                else:
                    row[tech] = cfg["produktion_faktor"][area][tech][ty] * ref.loc[area, tech]
                    row[f"{tech}_kilde"] = "faktor"
            twh = (cfg.get("forbrug_oevrigt_TWh") or {}).get(area, {}).get(ty)
            if twh is not None:
                row["oevrigt"], row["oevrigt_kilde"] = float(twh), "AF26-TWh"
            else:
                row["oevrigt"] = cfg["forbrug_oevrigt_faktor"][area][ty] * ref.loc[area, "oevrigt"]
                row["oevrigt_kilde"] = "faktor"
            rows.append(row)
    return pd.DataFrame(rows)


def factors(cfg: dict, hist: pd.DataFrame) -> pd.DataFrame:
    """Skaleringsfaktor pr. område, målår og vejrår = mål-TWh / vejrårets TWh."""
    ann = annual_twh(cfg, hist)
    tg = targets(cfg, hist)
    rows = []
    for _, t in tg.iterrows():
        for wy in cfg["historiske_aar"]:
            a = ann.loc[(t["omraade"], wy)]
            row = {"omraade": t["omraade"], "maalaar": t["maalaar"], "vejraar": wy}
            for c in TECH + ["oevrigt"]:
                row[c] = t[c] / a[c]
                row[f"{c}_maal_TWh"] = t[c]
            rows.append(row)
    return pd.DataFrame(rows)


def build(cfg: dict, hist: pd.DataFrame) -> pd.DataFrame:
    fac = factors(cfg, hist).set_index(["omraade", "maalaar", "vejraar"])
    basis = cfg["datacentre"]["basis_TWh"]
    forloeb = cfg["datacentre"].get("forloeb") or {}
    keep = ["time_utc", "time_dk", "dato", "time_paa_doegn", "omraade", "vejraar"]
    hist = hist[hist["vejraar"].isin(cfg["historiske_aar"])]

    parts = []
    # Faktiske historiske timer
    f = hist[keep].copy()
    f["maalaar"], f["variant"] = HIST, FAKTISK
    for tech in TECH:
        f[tech] = hist[tech]
    f["datacentre"] = hist["omraade"].map(lambda a: twh_to_mw(basis[a]))
    f["forbrug_oevrigt"] = hist["forbrug"] - f["datacentre"]
    parts.append(f)

    CAP_LOG.clear()
    for (area, ty, wy), fr in fac.iterrows():
        h = hist[(hist["omraade"] == area) & (hist["vejraar"] == wy)]
        dc_basis = twh_to_mw(basis[area])
        # Skalér hver teknologi én gang (ens for alle datacenter-varianter) og klip ved kapaciteten
        scaled = {}
        for tech in TECH:
            x = h[tech].to_numpy() * fr[tech]
            cap = capacity(cfg, area, tech, ty)
            before = float(x.max())
            moved = 0.0
            if cap is not None:
                x, moved = cap_keep_energy(x, cap)
            scaled[tech] = x
            CAP_LOG.append({"omraade": area, "maalaar": ty, "vejraar": wy, "teknologi": tech,
                            "maks_foer_MW": round(before), "kapacitet_MW": cap,
                            "maks_efter_MW": round(float(x.max())), "flyttet_energi_pct": round(100 * moved, 2)})
        variants = {UDEN: dc_basis}
        for name, traj in forloeb.items():
            variants[name] = twh_to_mw(traj[area][ty])
        for vname, dc in variants.items():
            s = h[keep].copy()
            s["maalaar"], s["variant"] = str(ty), vname
            for tech in TECH:
                s[tech] = scaled[tech]
            s["forbrug_oevrigt"] = (h["forbrug"] - dc_basis) * fr["oevrigt"]
            s["datacentre"] = dc
            parts.append(s)

    out = pd.concat(parts, ignore_index=True)
    out["ve"] = out[TECH].sum(axis=1)
    out["forbrug"] = out["forbrug_oevrigt"] + out["datacentre"]
    out["residual"] = out["forbrug"] - out["ve"]
    for c in TECH + ["ve", "forbrug_oevrigt", "datacentre", "forbrug", "residual"]:
        out[c] = out[c].astype("float32")
    for c in ["omraade", "maalaar", "variant"]:
        out[c] = out[c].astype("category")
    return out


def longest_run(mask: np.ndarray) -> tuple[int, int]:
    """Længste sammenhængende række af True. Returnerer (længde, startindeks)."""
    best, start, cur, cur_start = 0, -1, 0, 0
    for i, v in enumerate(mask):
        if v:
            if cur == 0:
                cur_start = i
            cur += 1
            if cur > best:
                best, start = cur, cur_start
        else:
            cur = 0
    return best, start


def metrics(scen: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in scen.groupby(["omraade", "vejraar", "maalaar", "variant"], observed=True):
        g = g.sort_values("time_utc")
        r = g["residual"].to_numpy()
        run, start = longest_run(r > 0)
        rows.append({
            "omraade": key[0], "vejraar": key[1], "maalaar": key[2], "variant": key[3],
            "underskudstimer": int((r > 0).sum()),
            "underskudsenergi_GWh": float(r.clip(min=0).sum() / 1000),
            "maks_underskud_MW": float(r.max()),
            "laengste_periode_t": int(run),
            "laengste_periode_start": g["time_dk"].iloc[start] if start >= 0 else pd.NaT,
            "timer_i_alt": len(r),
        })
    return pd.DataFrame(rows)


def sanity_checks(scen: pd.DataFrame, m: pd.DataFrame, cfg: dict) -> list[str]:
    """A4: automatic checks that run every time the data are rebuilt. Each line starts with OK or FEJL."""
    out = []

    def check(ok: bool, text: str):
        out.append(f"- {'OK  ' if ok else 'FEJL'} {text}")

    num = scen[TECH + ["ve", "forbrug", "datacentre", "residual"]].astype("float64")
    check(not num.isna().any().any(), "ingen manglende værdier")
    check((num[TECH] >= -1e-6).all().all(), "vind og sol er aldrig negative")
    check(np.allclose(num["ve"], num[TECH].sum(axis=1), atol=0.5), "VE = havvind + landvind + sol i hver time")
    check(np.allclose(num["residual"], num["forbrug"] - num["ve"], atol=0.5),
          "residuallast = forbrug − vind − sol i hver time")
    check(bool((num["residual"] <= num["forbrug"] + 0.5).all()), "underskud ≤ forbrug i hver time")
    sc = scen[scen["maalaar"] != HIST]
    dc_const = sc.groupby(["omraade", "maalaar", "vejraar", "variant"], observed=True)["datacentre"].nunique().max() == 1
    check(bool(dc_const), "datacenterforbruget er konstant i alle timer i hvert scenarie")
    # annual totals after capping still match the AF26 targets
    tg = targets(cfg, pd.read_parquet(PROC / "hourly_hist.parquet"))
    worst = 0.0
    for _, t in tg.iterrows():
        g = sc[(sc["omraade"] == t["omraade"]) & (sc["maalaar"] == str(t["maalaar"])) & (sc["variant"] == UDEN)]
        for tech in TECH:
            annual = g.groupby("vejraar", observed=True)[tech].sum() / 1e6
            worst = max(worst, float((annual / t[tech] - 1).abs().max()))
    check(worst < 0.001, f"årsproduktionen pr. vejrår = AF26-målet (største afvigelse {100 * worst:.3f} %)")
    # with minus without data-centre growth: never fewer deficit hours
    piv = m[m["maalaar"].astype(str) != HIST].pivot_table(index=["omraade", "maalaar", "vejraar"], columns="variant",
                                                          values="underskudstimer", observed=True)
    others = [c for c in piv.columns if c not in (UDEN, FAKTISK)]
    check(all((piv[c] >= piv[UDEN]).all() for c in others), "med datacentervækst er der aldrig færre underskudstimer end uden")
    # month and hour-of-day counts add up to the annual number
    sc2 = sc.assign(u=sc["residual"] > 0, md=sc["time_dk"].dt.month)
    keys = ["omraade", "maalaar", "vejraar", "variant"]
    yr = sc2.groupby(keys, observed=True)["u"].sum()
    by_m = sc2.groupby(keys + ["md"], observed=True)["u"].sum().groupby(level=keys, observed=True).sum()
    by_h = sc2.groupby(keys + ["time_paa_doegn"], observed=True)["u"].sum().groupby(level=keys, observed=True).sum()
    check(bool((yr == by_m).all() and (yr == by_h).all()), "månedssøjler og søjler pr. time summer til årstallet")
    return out


def datatest(m: pd.DataFrame, cfg: dict, checks: list[str] | None = None) -> str:
    forloeb = list((cfg["datacentre"].get("forloeb") or {}).keys())
    lines = ["# Datatest: underskudstimer pr. scenarie", ""]
    if checks:
        lines += ["## Automatiske tjek", ""] + checks + [""]
    if cfg.get("status") != "AF26":
        lines += ["**OBS: scenarieparametrene er EKSEMPLER, ikke AF26.**", ""]
    piv = m.pivot_table(index=["omraade", "vejraar"], columns=["maalaar", "variant"],
                        values="underskudstimer", observed=True)
    lines += ["## Underskudstimer", "", piv.to_markdown() if hasattr(piv, "to_markdown") else piv.to_string(), ""]

    lines += ["## Datacentrenes effekt sammenlignet med vejrets", "",
              "Effekt = underskudstimer med datacentervækst minus uden. "
              "Vejrspredning = forskellen mellem det bedste og værste vejrår uden datacentervækst. "
              "Er effekten på niveau med eller større end vejrspredningen, er datacentrenes betydning tydelig.", ""]
    for name in forloeb:
        for area in sorted(m["omraade"].unique()):
            for ty in cfg["maalaar"]:
                sel = m[(m["omraade"] == area) & (m["maalaar"] == str(ty))]
                med = sel[sel["variant"] == name].set_index("vejraar")
                uden = sel[sel["variant"] == UDEN].set_index("vejraar")
                eff = med["underskudstimer"] - uden["underskudstimer"]
                spread = uden["underskudstimer"].max() - uden["underskudstimer"].min()
                e_eff = (med["underskudsenergi_GWh"] / uden["underskudsenergi_GWh"] - 1) * 100
                lines.append(f"- {name}, {area}, {ty}: +{eff.min():.0f} til +{eff.max():.0f} underskudstimer "
                             f"(gns. {eff.mean():.0f}); vejrspredning {spread:.0f} timer; "
                             f"underskudsenergi +{e_eff.mean():.0f} %")
    if CAP_LOG:
        c = pd.DataFrame(CAP_LOG)
        g = c.groupby(["omraade", "maalaar", "teknologi"]).agg(
            maks_foer_MW=("maks_foer_MW", "max"), kapacitet_MW=("kapacitet_MW", "first"),
            maks_efter_MW=("maks_efter_MW", "max"), flyttet_energi_pct=("flyttet_energi_pct", "max")).reset_index()
        lines += ["", "## Kapacitetstjek (højeste time på tværs af vejrår)", "",
                  "Timer over kapaciteten er klippet, og energien er fordelt på de øvrige timer (årssum uændret). "
                  "Mangler kapaciteten, er der ikke klippet: tjek selv maks mod AF26.", "",
                  g.to_markdown(index=False) if hasattr(g, "to_markdown") else g.to_string(index=False)]
        mangler = g[g["kapacitet_MW"].isna() & (g["teknologi"] == "sol")]
        if len(mangler):
            lines += ["", "**OBS: solkapaciteten mangler for " +
                      ", ".join(f"{r.omraade} {r.maalaar}" for r in mangler.itertuples()) +
                      ". Udfyld kapacitet_MW i config/scenarier.yaml.**"]
    return "\n".join(lines)


def main() -> None:
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    hist = pd.read_parquet(PROC / "hourly_hist.parquet")
    scen = build(cfg, hist)
    scen.to_parquet(PROC / "scenarios.parquet", index=False)
    m = metrics(scen)
    m.to_csv(PROC / "metrics.csv", index=False)
    fac = factors(cfg, hist)
    fac.to_csv(PROC / "factors.csv", index=False)
    tg = targets(cfg, hist)
    checks = sanity_checks(scen, m, cfg)
    report = datatest(m, cfg, checks)
    if any("FEJL" in c for c in checks):
        print("\n*** NOGLE TJEK FEJLEDE – se datatest.md ***\n")
    (PROC / "datatest.md").write_text(report, encoding="utf-8")
    meta_path = PROC / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta["parametre"] = cfg.get("status", "ukendt")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Scenarier: {len(scen):,} rækker -> data/processed/scenarios.parquet")
    print("Mål-TWh pr. område og målår:\n" + tg.round(2).to_string(index=False) + "\n")
    print(report)


if __name__ == "__main__":
    main()
