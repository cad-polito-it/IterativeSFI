from .googlenet_cifar10 import get_googlenet
from .mnist_cnn import get_mnist_cnn
from .mnist_mlp import get_mnist_mlp, test_model, train_with_early_stopping
from .banknote_mlp import get_banknote_mlp
from .vgg_cifar10 import get_vgg11_cifar10
from .densenet_cifar10 import get_densenet
from .vgg_GTSRB import get_vgg11_gtsrb
from .resnet_GTSRB import get_resnet20_gtsrb
from .vit_cifar10 import get_vit_cifar10

# TODO: CAMBIARA da vgg11 a vgg11_cifar10 per coerenza con altri nomi, potrei farlo anche per googlenet e densenet
networks = {
    "mnist_cnn": get_mnist_cnn,
    'mnist_mlp': get_mnist_mlp,
    'banknote_mlp': get_banknote_mlp,
    "googlenet": get_googlenet,
    "vgg11": get_vgg11_cifar10,
    "densenet": get_densenet,
    "vgg11_gtsrb": get_vgg11_gtsrb,
    "resnet20_gtsrb": get_resnet20_gtsrb,
    "vit_cifar10": get_vit_cifar10
}

def get_network(name, **kwargs):
    """Network"""
    return networks[name.lower()](**kwargs)
