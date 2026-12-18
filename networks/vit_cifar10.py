from transformers import ViTForImageClassification

def get_vit_cifar10():
    model_id = 'verypro/vit-base-patch16-224-cifar10'
    # image_processor = ViTImageProcessor.from_pretrained(model_id)
    model = ViTForImageClassification.from_pretrained(model_id)
    # model.to(device)
    # model.eval()
    return model