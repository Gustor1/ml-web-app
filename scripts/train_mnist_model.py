from apps.mnist.backend.app.model import save_model, train_baseline_model
from apps.mnist.backend.app.settings import get_settings


def main() -> None:
    settings = get_settings()
    bundle = train_baseline_model()
    save_model(bundle, settings.model_path)
    print(f"Model saved to {settings.model_path} with accuracy {bundle.accuracy:.4f}")


if __name__ == "__main__":
    main()
