from matplotlib.pyplot import imshow

from models.models import SegmentationModule, build_encoder, build_decoder
from src.eval import segment_image
from utils.constants import DEVICE




path_image = 'w1.jpg'

# Model weights (encoder and decoder)
weights_encoder = 'model_weights/best_encoder_epoch_19.pth'
weights_decoder = 'model_weights/best_decoder_epoch_19.pth'
net_encoder = build_encoder(weights_encoder)
net_decoder = build_decoder(weights_decoder)





segmentation_module = SegmentationModule(net_encoder, net_decoder)
segmentation_module = segmentation_module.to(DEVICE).eval()
segmentation_mask = segment_image(segmentation_module, path_image)
# imshow(SegmentationModule(net_encoder, net_decoder))
