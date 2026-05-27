from autogreen.training.train_multitask import parse_args, train

if __name__ == "__main__":
    args = parse_args()
    train(
        train_path=args.train,
        valid_path=args.valid,
        model_name=args.model_name,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lambda_mixed=args.lambda_mixed,
        lambda_action=args.lambda_action,
        seed=args.seed,
    )
