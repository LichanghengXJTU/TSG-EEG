"""Native comparison baselines; protocol names do not add extra model rows."""
from pathlib import Path
from .contract import ROW_IDS, SELECTORS


def add_parser(subparsers):
    parser = subparsers.add_parser('baseline', help='Native HIVE/ViEEG retrieval')
    commands = parser.add_subparsers(dest='baseline_command', required=True)
    for command in ('tune', 'train', 'evaluate'):
        p = commands.add_parser(command)
        p.add_argument('--config', type=Path)
        for flag in ('data-root', 'source-root', 'source-lock', 'output'):
            p.add_argument('--' + flag, type=Path)
        p.add_argument('--device')
        if command != 'evaluate':
            p.add_argument('--method', choices=ROW_IDS)
            p.add_argument('--selector', choices=SELECTORS)
            p.add_argument('--subject', type=int, choices=range(1, 11))
        if command == 'train':
            p.add_argument('--seed', type=int, choices=range(2025, 2030))
            p.add_argument('--selection', type=Path)
            p.add_argument('--recipe', type=Path)
        if command != 'tune': p.add_argument('--protocol-root', type=Path)
        if command == 'evaluate': p.add_argument('--checkpoint', type=Path)
        p.set_defaults(func=run, handler=run)
    p = commands.add_parser('prepare-visuals')
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--asset-root', type=Path)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--parquet-root', type=Path, help='Convert HIVE authors parquet shards before extraction')
    p.set_defaults(func=run, handler=run)
    return parser


def run(args):
    if args.baseline_command == 'prepare-visuals':
        from .contract import Paths
        from .visuals import prepare_visuals
        paths = Paths.resolve(args.data_root, asset_root=args.asset_root)
        if args.parquet_root:
            from .prepare_hive import prepare
            prepare(paths, args.parquet_root)
        prepare_visuals(paths, args.device)
        return {'state': 'prepared'}
    import inspect
    from . import runner
    function = getattr(runner, args.baseline_command)
    values = {}
    if args.config:
        from tsgeeg.runtime.paths import load_config, relative_to_config
        config = load_config(args.config)
        values = {key: value for key, value in config.items() if key in inspect.signature(function).parameters}
        for key in ('data_root', 'source_root', 'source_lock', 'output', 'selection', 'recipe', 'checkpoint', 'protocol_root'):
            if values.get(key) is not None: values[key] = relative_to_config(values[key], config)
    for key in inspect.signature(function).parameters:
        if getattr(args, key, None) is not None: values[key] = getattr(args, key)
    missing = [key for key, value in inspect.signature(function).parameters.items()
               if value.default is inspect.Parameter.empty and key not in values]
    if missing: raise ValueError('Missing arguments: ' + ', '.join(missing))
    return function(**values)
