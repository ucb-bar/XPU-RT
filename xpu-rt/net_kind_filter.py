"""Opt-in per-network machine-kind / width filter (hw-suite PREDECLARE H9p-h).

    XPURT_NET_KIND_FILTER="<net>:<kind>[/<widths>][@<cores>][;<net>:<kind>[/<widths>][@<cores>]...]"

e.g. "ctrl:cpu_e/4" or "student:cpu_e/2,4". H9p-l: "@<cores>" (core indices within the kind, e.g.
"seg:cpu_p/1@2" or "ctrl:cpu_p/2@0,1") also pins the core group: only the group of exactly those cores is kept (team
pinning). H9p-m: "<net>:!<kind>@<cores>" EXCLUDES every core group of that kind containing any of those cores
(e.g. "seg:!cpu_p@0,1"); a network with only exclusion entries keeps every other option. For each named network, every option
(core group) of its dispatches whose kind is not <kind>, or whose width is not
in <widths> (when given), is priced out (codegen_contract.PRICED_OUT_MS) before
solving, the same way XPURT_SHARD_ONLY_NETS and the codegen contract remove
options. Several entries for one network are a union. Networks that are not
named keep every option. Unset or empty: nothing is read or changed, so the
workload (and every solve) is the one it was without this module.

A dispatch left with no usable option is an error (SystemExit): the filter
never falls back to a removed option silently.
"""
import os

ENV = "XPURT_NET_KIND_FILTER"


def parse(text: str | None) -> dict[str, list[tuple]]:
    """'ctrl:cpu_e/4;x:cpu_p;s:cpu_p/1@2' -> {'ctrl': [('cpu_e', {4})], 'x': [('cpu_p', None)], 's': [('cpu_p', {1}, {2})]}
    (a third element, the pinned core set, only when '@' is given)."""
    out: dict[str, list[tuple]] = {}
    for part in (text or "").split(";"):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise SystemExit(f"{ENV}: entry {part!r} is not <net>:<kind>[/<widths>]")
        net, rest = (s.strip() for s in part.split(":", 1))
        if rest.startswith("!"):                     # H9p-m exclusion: !<kind>@<cores>
            kind, at, cs = rest[1:].partition("@")
            kind = kind.strip().lower()
            try:
                cores = frozenset(int(c) for c in cs.split(",") if c.strip())
            except ValueError:
                raise SystemExit(f"{ENV}: cores in {part!r} must be integers")
            if not net or not kind or not at or not cores:
                raise SystemExit(f"{ENV}: exclusion entry {part!r} is not <net>:!<kind>@<cores>")
            out.setdefault(net, []).append(("!", kind, cores))
            continue
        rest, at, cs = rest.partition("@")
        kind, _, ws = rest.partition("/")
        kind = kind.strip().lower()
        if not net or not kind:
            raise SystemExit(f"{ENV}: entry {part!r} is not <net>:<kind>[/<widths>]")
        widths = None
        if ws.strip():
            try:
                widths = frozenset(int(w) for w in ws.split(",") if w.strip())
            except ValueError:
                raise SystemExit(f"{ENV}: widths in {part!r} must be integers")
            if not widths or min(widths) < 1:
                raise SystemExit(f"{ENV}: widths in {part!r} must be >= 1")
        if at:
            try:
                cores = frozenset(int(c) for c in cs.split(",") if c.strip())
            except ValueError:
                raise SystemExit(f"{ENV}: cores in {part!r} must be integers")
            if not cores:
                raise SystemExit(f"{ENV}: '@' in {part!r} needs at least one core index")
            out.setdefault(net, []).append((kind, widths, cores))
        else:
            out.setdefault(net, []).append((kind, widths))
    return out


def from_env() -> dict | None:
    """The parsed filter, or None when the env var is unset or empty."""
    text = os.environ.get(ENV, "")
    return parse(text) if text.strip() else None


def _net_of(op, nets_by_len) -> str | None:
    """The base network an op belongs to: its name is <net>[<instance>]_<dispatch>."""
    name = str(op.operation_name or "")
    for net in nets_by_len:
        if name.startswith(net):
            rest = name[len(net):]
            if rest[:1] == "_" or rest[:1].isdigit():
                return net
    return None


def allowed_combos(spec, combos) -> list[int]:
    """Indices of the combinations (core groups) one network's entries allow."""
    from workload_factory import machine_type_prefix
    keep = []
    for k, c in enumerate(combos):
        kind = machine_type_prefix(c[0]).lower()
        idx = frozenset(int(m.split("#")[1]) for m in c if "#" in m)
        pos = [e for e in spec if e[0] != "!"]
        if pos and not any(e[0] == kind and (e[1] is None or len(c) in e[1]) and (len(e) < 3 or idx == e[2]) for e in pos):
            continue
        if any(e[0] == "!" and e[1] == kind and idx & e[2] for e in spec):   # H9p-m exclusions
            continue
        keep.append(k)
    return keep


def apply(workload, networks, filt: dict, priced_out: float) -> dict:
    """Price out the filtered networks' other options in place. Returns stats."""
    unknown = sorted(set(filt) - set(networks))
    if unknown:
        raise SystemExit(f"{ENV}: network(s) {unknown} not in the spec (have {sorted(networks)})")
    combos = workload.get_machine_combinations()
    allow = {net: set(allowed_combos(spec, combos)) for net, spec in filt.items()}
    for net, ks in allow.items():
        if not ks:
            raise SystemExit(f"{ENV}: {net}: no core group of the hardware matches {filt[net]}")
    nets_by_len = sorted(networks, key=len, reverse=True)
    stats = {net: {"allowed_combos": sorted(["+".join(combos[k]) for k in allow[net]]),
                   "ops": 0, "options_removed": 0} for net in filt}
    for op in workload.operations:
        net = _net_of(op, nets_by_len)
        if net not in allow:
            continue
        op.processing_times = list(op.processing_times)
        st = stats[net]
        st["ops"] += 1
        for k in range(min(len(combos), len(op.processing_times))):
            if k not in allow[net] and op.processing_times[k] < priced_out:
                op.processing_times[k] = priced_out
                st["options_removed"] += 1
    return {"filter": os.environ.get(ENV, ""), "networks": stats}


def check_usable(workload, networks, filt: dict, priced_out: float) -> list[str]:
    """Ops of filtered networks that have no option below priced_out (after the codegen contract)."""
    nets_by_len = sorted(networks, key=len, reverse=True)
    bad = []
    for op in workload.operations:
        net = _net_of(op, nets_by_len)
        if net in filt and not any(float(p) < priced_out for p in op.processing_times):
            bad.append(str(op.operation_name))
    return bad
