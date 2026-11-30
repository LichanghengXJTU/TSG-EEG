"""Raw NEMAR EEG preparation."""
from pathlib import Path


def add_parser(subparsers):
    parser = subparsers.add_parser('data', help='Prepare canonical THINGS-EEG2 arrays')
    commands = parser.add_subparsers(dest='data_command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--data-root', required=True, type=Path,
                         help='Dataset workspace containing data/raw/nm000232')
    prepare.add_argument('--subjects', nargs='+', type=int, choices=range(1, 11), default=[8])
    prepare.add_argument('--workers', type=int, default=1)
    prepare.set_defaults(func=run, handler=run)
    return parser


def run(args):
    from tsgeeg_baselines.contract import Paths
    from .preprocess import prepare_data
    prepare_data(Paths.resolve(args.data_root), tuple(args.subjects), workers=args.workers)
    return {'subjects': args.subjects, 'state': 'prepared'}
