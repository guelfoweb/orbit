"""Inspect the active Qwen4 CPU router and manage its saved RAM selection."""
import argparse
import json
import sys
import time
from orbit.expert_profiles import MODES
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request(base, change=None):
    data = json.dumps(change).encode() if change is not None else None
    req = Request(base + "/diagnostics/expert-map", data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=60 if change else 5) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise ValueError(json.loads(exc.read(4096)).get('error', str(exc))) from exc
    if not result.get("available"):
        raise ValueError("Load a supported Qwen4 CPU model with the Orbit expert observer")
    return result


def ranked(data, phase):
    phases = ('prefill', 'decode') if phase == 'all' else (phase,)
    experts = data["experts"]
    rows = []
    for layer in range(data['layers']):
        counts = [0]*experts
        for key in phases:
            if key in data:
                counts = [a+b for a, b in zip(counts, data[key][layer][:experts])]
        tokens = sum(counts)//data['k']
        rows.extend((layer, i, hits, tokens) for i, hits in enumerate(counts) if hits)
    return sorted(rows, key=lambda x: -x[2])


def select(data, phase, mib):
    policy = data['residency']
    if not policy['available'] or not 1 <= mib <= policy['max_mib']:
        raise ValueError("Expert pinning unavailable or budget outside 1–512 MiB")
    if data['status'] != 'complete' or data.get('rejected'):
        raise ValueError("Automatic selection requires a completed trace without rejected samples")
    page = policy["page_size"]
    left = mib*1024**2
    pairs = []
    for layer, expert, _, _ in ranked(data, phase):
        cost = sum(((offset+expert*s) % page + s + page-1)//page*page for offset, s in policy['layout'][layer])
        if cost <= left:
            left -= cost
            pairs.append([layer, expert])
    if not pairs:
        raise ValueError("No experts fit. Check the phase and budget")
    return pairs


def report(data, args):
    if args.json:
        print(json.dumps(data), flush=True)
        return
    r = data["residency"]
    print(f"{data['model']} · CPU · {data['status']} · tracking {'on' if data['enabled'] else 'off'}")
    if r['available']:
        if 'profile_mode' in r:
            label = {'optimized': 'Orbit optimized', 'adaptive': 'Adaptive', 'custom': 'Custom'}
            print(f"Expert memory · {label[r['profile_mode']]}")
        print(f"{len(r['pairs'])} pinned · {r['locked_bytes']/1048576:.2f} MiB · {r['origin']}")
        cache = r.get('dynamic', {})
        if cache.get('budget_mib'):
            print(f"Dynamic cache · {cache.get('resident_bytes',0)/2**30:.2f} / "
                  f"{cache['budget_mib']//1024} GiB · {cache['pairs']} pairs")
            warm = r.get('warm_start')
            if warm is not None:
                details = 'off'
                if warm['enabled']:
                    details = f"{warm['saved_pairs']} pairs saved for next load"
                    if warm.get('restored_pairs'):
                        details += f" · {warm['restored_pairs']} restored in {warm['elapsed_ms']/1000:.2f}s"
                    if 'first_reused' in warm:
                        details += f" · {warm['first_reused']} used on first model call"
                    if warm.get('skipped'):
                        details += ' · skipped due to memory limits'
                print('Warm start · ' + details)
    print(f"{data.get('history_size',0)} completed traces in memory")
    if r.get("warning"):
        print(r['warning'], file=sys.stderr)
    ranking = ranked(data, args.phase)
    if ranking:
        selected = {tuple(p) for p in r.get("pairs", ())}
        total = sum(row[2] for row in ranking)
        hits = sum(n for l, e, n, _ in ranking if (l, e) in selected)
        print(f"{args.phase} · {total:,} selections · {len(ranking):,} distinct pairs · {hits/total:.1%} pinned")
        for l, e, n, tokens in ranking[:args.top]:
            print(f"L{l:<3} E{e:<4} {n:>5}/{tokens} tokens  {n/tokens:>6.1%}" + ("  *" if (l, e) in selected else ""))
    elif not data.get("run_id"):
        print("No trace yet. Use 'orbit experts run' or 'orbit experts on'.")
    if data.get("rejected"):
        print(f"{data['rejected']} samples rejected. Trace incomplete.", file=sys.stderr)


def main(argv):
    parser = argparse.ArgumentParser(prog="orbit experts", description=__doc__)
    parser.add_argument("action", choices=("status", "mode", "watch", "on", "off", "run", "save", "cache", "clear", "suggest", "forget"),
                        nargs="?", default="status")
    parser.add_argument("prompt", nargs="?", help="test prompt for run, or optimized / adaptive / custom for mode")
    parser.add_argument("--port", type=int, default=12120, help="local native server port")
    parser.add_argument("--phase", choices=("all", "prefill", "decode"), default="all")
    parser.add_argument("--top", type=int, default=8, help="number of ranked experts to print")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--budget-mib", type=int, default=256, help="pinned pages only, 1–512 MiB")
    parser.add_argument("--cache-gib", type=int, choices=(0, 2, 4, 8),
                        help="dynamic file cache for save or cache (0 turns it off)")
    parser.add_argument("--warm-start", choices=("on", "off"),
                        help="remember frequently used dynamic experts and preload them at the next CPU startup")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pair", action="append", metavar="L:E", help="pin a layer and expert, repeatable")
    group.add_argument("--most-used", action="store_true", help="fill budget in descending hit order")
    group.add_argument("--history", action="store_true", help="use recent completed traces for selection")
    parser.add_argument("--json", action="store_true", help="include all counts and the saved selection")
    args = parser.parse_args(argv)
    if args.action == 'mode':
        if args.prompt not in MODES:
            parser.error("Use orbit experts mode optimized, adaptive or custom")
    elif (args.action == 'run') != bool(args.prompt and args.prompt.strip()):
        parser.error("Provide a nonempty prompt for run only")
    if not 1 <= args.port <= 65535 or not 1 <= args.max_tokens <= 2048 or not 1 <= args.top <= 10240:
        parser.error("Invalid port, token limit or ranking size")
    if (args.action == 'save') != bool(args.pair or args.most_used or args.history):
        parser.error("Use save with --pair L:E, --most-used or --history")
    if args.action == 'cache' and args.cache_gib is None and args.warm_start is None:
        parser.error("Choose --cache-gib 0, 2, 4 or 8, or --warm-start on or off")
    if args.warm_start is not None and args.action not in ('cache','save'):
        parser.error("Use --warm-start with save or cache")
    if args.cache_gib is not None and args.action not in ('cache','save'):
        parser.error("Use --cache-gib with save or cache")
    base = f'http://127.0.0.1:{args.port}'
    try:
        d = request(base)
        action = args.action
        if action == 'mode':
            if args.prompt not in d['residency'].get('profile_modes', ()):
                raise ValueError("This mode requires a compatible model and an updated CPU observer")
            d = request(base, dict(action='mode', artifact_set_sha256=d['artifact_set_sha256'],
                                   mode=args.prompt))
            if d['residency'].get('profile_mode') != args.prompt:
                raise ValueError("The server did not confirm the requested expert mode")
        if action in ('on','off'):
            d = request(base, {"enabled": action == 'on'})
        if action == 'suggest' or args.history:
            preview = request(base, dict(action='suggest',artifact_set_sha256=d['artifact_set_sha256'],
                                         phase=args.phase,budget_mib=args.budget_mib,run_id=d['run_id']))
            proposal = preview['suggestion']
            if action == 'suggest':
                if args.json:
                    print(json.dumps(preview))
                else:
                    print(f"{len(proposal['pairs'])} proposed from {proposal['runs']} traces · no change applied")
                    if proposal['checks']:
                        print(f"{proposal['checks']} unseen runs · {proposal['coverage']:.2%} of hits "
                              f"vs {proposal['last_only']:.2%} using the previous run alone")
                        print(f"{proposal['used']}/{proposal['predicted']} proposed pairs used at least once")
                    print(' '.join(f"L{l}:E{e}" for l,e in proposal['pairs'][:args.top]))
                return 0
        if action in ('save','cache','clear','forget'):
            change = dict(action=action, artifact_set_sha256=d['artifact_set_sha256'])
            if action in ('save','cache'):
                r = d['residency']
                budget = args.budget_mib
                if action == 'cache':
                    if r.get('profile_mode', 'custom') != 'custom':
                        raise ValueError("Choose Custom before editing cache settings")
                    if not r.get('pairs'):
                        raise ValueError("Save a pinned selection before changing its dynamic cache")
                    pairs, budget = r['pairs'], r['budget_mib']
                elif args.history:
                    pairs = proposal['pairs']
                elif args.pair:
                    pairs = [[int(n) for n in p.split(':')] for p in args.pair]
                else:
                    pairs = select(d, args.phase, args.budget_mib)
                if args.cache_gib is not None and 'dynamic' not in r:
                    raise ValueError("Update the CPU observer and reload the model to use the dynamic cache")
                if 'dynamic' in r:
                    change['dynamic_mib'] = r['dynamic']['budget_mib'] if args.cache_gib is None else args.cache_gib*1024
                    if change['dynamic_mib'] not in r.get('dynamic_options_mib', (0, 2048, 4096)):
                        raise ValueError("Update the CPU observer and reload the model to use this cache size")
                if args.warm_start is not None and 'warm_start' not in r:
                    raise ValueError("Update the CPU observer and reload the model to use warm start")
                if 'warm_start' in r:
                    if args.warm_start == 'on' and not change.get('dynamic_mib'):
                        raise ValueError("Warm start requires --cache-gib 2, 4 or 8")
                    enabled = r['warm_start']['enabled'] if args.warm_start is None else args.warm_start == 'on'
                    change['warm_start'] = bool(change.get('dynamic_mib') and enabled)
                change.update(version=1, action='apply', pairs=pairs, budget_mib=budget,
                              run_id=d['run_id'])
            d = request(base, change)
        if action == 'run':
            from orbit.backend.llama_server import LlamaServerBackend
            if len(args.prompt)>8000:
                parser.error("Use a prompt of up to 8,000 characters")
            transient = not d['enabled']
            if transient:
                request(base, {"enabled":True})
            try:
                backend = LlamaServerBackend(base_url=base, timeout=900, thinking=False)
                result = backend.chat_stream([{'role':'user','content':args.prompt}], tools=None,
                                             temperature=0.0, max_tokens=args.max_tokens,
                                             on_delta=lambda s: None)
            finally:
                if transient:
                    request(base, {"enabled":False})
            d = request(base)
            if args.json:
                d.update(answer=result.content, finish_reason=result.finish_reason)
            else:
                print(result.content, '\n')
        while True:
            if action == 'watch' and sys.stdout.isatty() and not args.json:
                print('\033[2J\033[H',end='')
            report(d, args)
            if action != 'watch':
                return 0
            time.sleep(.6 if d['status']=='running' else 1.5)
            d = request(base)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Expert LAB error: {exc}",file=sys.stderr)
        return 1
