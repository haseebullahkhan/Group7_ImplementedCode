"""One entry point for collecting, analyzing, and demonstrating the study."""
import argparse
from .common import ROOT, load_config


def main():
    parser = argparse.ArgumentParser(description='Confidence-gated calibration of LLM judges')
    parser.add_argument('--config', default=str(ROOT / 'configs/experiment.json'))
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run', help='Collect real judgments; resumes existing results')
    run.add_argument('--output', default=str(ROOT / 'results/main'))
    run.add_argument('--models', nargs='+')
    run.add_argument('--limit', type=int, help='Pilot only: first N pairs; use a separate output directory')
    run.add_argument('--workers', type=int, help='Concurrent requests; the configured rate limit still applies')
    analysis = sub.add_parser('analyze', help='Compute metrics and select thresholds using dev only')
    analysis.add_argument('--output', default=str(ROOT / 'results/main'))
    demo = sub.add_parser('demo', help='Walk through a real cached example without API calls')
    demo.add_argument('--output', default=str(ROOT / 'results/main'))
    demo.add_argument('--model', default='lightning-30b')
    demo.add_argument('--pair')
    demo.add_argument('--threshold', type=float)
    demo.add_argument('--show-reviews', action='store_true')
    live = sub.add_parser('live-gate', help='Make real conditional API calls for one example')
    live.add_argument('--model', default='lightning-30b')
    live.add_argument('--pair', default='faireval-001')
    live.add_argument('--threshold', type=float)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == 'run':
        from .experiment import run
        if args.workers is not None:
            if args.workers < 1:
                parser.error('--workers must be positive')
            config['workers'] = args.workers
        if args.limit and args.output == str(ROOT / 'results/main'):
            parser.error('Use --output results/pilot for a limited run.')
        run(config, args.output, args.models, args.limit)
    elif args.command == 'analyze':
        from .analyze import analyze
        analyze(config, args.output)
    elif args.command == 'demo':
        from .demo import demonstrate
        demonstrate(config, args)
    elif args.command == 'live-gate':
        from .live import demonstrate_live
        demonstrate_live(config, args)


if __name__ == '__main__':
    main()
