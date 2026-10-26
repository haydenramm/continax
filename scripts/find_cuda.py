import torch

if __name__ == "__main__":
    if torch.cuda.is_available():
        print("-----")
        print(f"CUDA available\n Current device: {torch.cuda.current_device()}")
        print("-----")

    else:
        print("ERROR: No cuda found.")
