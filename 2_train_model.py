import argparse


def train_model():
    # import ultralytics only when training (so --generate-diagram can run without it)
    try:
        from ultralytics import YOLO
    except Exception:
        raise RuntimeError("The 'ultralytics' package is required for training. Install it before running training.")

    model = YOLO('yolov8n-cls.pt')
    
    print("Starting training...")
    print("This may take 10-30 minutes depending on your GPU/CPU\n")
    
    results = model.train(
        data='dataset',
        epochs=10,
        imgsz=224,
        batch=16,
        patience=10,
        save=True,
        project='runs/train',
        name='shoplifting_model',
        plots=True
    )
    
    print("\n" + "="*10)
    print("Training Complete!")
    print("="*10)
    print(f"Best model saved at: runs/train/shoplifting_model/weights/best.pt")
    print(f"Training plots saved at: runs/train/shoplifting_model/")
    
    import shutil
    shutil.copy(
        'runs/train/shoplifting_model/weights/best.pt',
        'models/best.pt'
    )
    print("\nBest model copied to: models/best.pt")


def generate_diagrams():
    """Try to import and run the diagram generator. This is optional and will
    not raise an exception if Graphviz or the generator isn't available.
    """
    try:
        import generate_architecture_diagram as gad
    except Exception as e:
        print("Could not import 'generate_architecture_diagram'. Make sure the file exists in the project root.")
        print(f"Import error: {e}")
        return False

    # Respect the generator's internal verification if present
    try:
        if hasattr(gad, 'verify_graphviz') and not gad.verify_graphviz():
            return False
    except Exception:
        # If verify_graphviz itself fails for some reason, continue to attempt generation
        pass

    try:
        gad.main()
        # Confirm that output folder exists and contains at least one diagram
        import os
        arch_dir = os.path.join(os.getcwd(), 'architecture')
        if os.path.isdir(arch_dir) and any(f.endswith('.png') for f in os.listdir(arch_dir)):
            return True
        else:
            return False
    except Exception as e:
        print("An error occurred while generating diagrams:")
        print(e)
        return False


def main():
    parser = argparse.ArgumentParser(description='Train YOLOv8 classifier or generate architecture diagrams')
    parser.add_argument('--generate-diagram', action='store_true', help='Generate architecture diagrams and exit')
    args = parser.parse_args()

    if args.generate_diagram:
        print('Generating architecture diagrams...')
        ok = generate_diagrams()
        if ok:
            print('Diagrams generated in the architecture/ folder (if Graphviz is installed).')
        else:
            print('Diagrams were not generated. See messages above.')
        return

    # Default behaviour: train the model
    train_model()


if __name__ == "__main__":
    main()
