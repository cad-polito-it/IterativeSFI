from .cifar import get_cifar10
from .mnist import get_mnist
from .banknote import get_banknote
from .gtsrb import get_gtsrb

datasets = {
    "cifar10": get_cifar10,
    'mnist': get_mnist,
    'banknote': get_banknote,
    'gtsrb': get_gtsrb
}

def get_dataloaders(name, **kwargs):
    """Dataloaders"""
    return datasets[name.lower()](**kwargs)
