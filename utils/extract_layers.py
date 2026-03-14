
import argparse
import torch

parser = argparse.ArgumentParser(
        description="Extract Conv and Linear layer names from a PyTorch model."
    )

parser.add_argument(
    "-weights_path",
    type=str,
    help="Path to the saved PyTorch model (.pt or .pth)",
)

def load_state_dict(weights_path):
    ckpt = torch.load(weights_path, map_location="cpu")

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]

    return ckpt


def get_layer_names(state_dict):
    layer_names = []
    bn_params = ("running_mean", "running_var", "num_batches_tracked")

    bn_layers = set()
    for key in state_dict.keys():
        if any(p in key for p in bn_params):
            bn_layers.add(key.rsplit(".", 1)[0])

    for key in state_dict.keys():
        layer_name = key.rsplit(".", 1)[0]
        
        if layer_name not in bn_layers and layer_name not in layer_names:
            if "bn" in layer_name.lower(): 
                continue
                
            layer_names.append(layer_name)

    return layer_names


def main(args):
    state_dict = load_state_dict(args.weights_path)
    layers = get_layer_names(state_dict)
    print("\n".join(layers))


if __name__ == "__main__":
    args = parser.parse_args()
    main(args)
