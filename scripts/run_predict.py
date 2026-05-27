from autogreen.inference.predict import parse_args, predict_file

if __name__ == "__main__":
    args = parse_args()
    predict_file(
        input_path=args.input,
        model_dir=args.model_dir,
        output_path=args.output,
        batch_size=args.batch_size,
        max_length=args.max_length,
        action_threshold=args.action_threshold,
    )
