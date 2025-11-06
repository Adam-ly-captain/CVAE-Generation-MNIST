from .base import BaseModel, BaseComponent
from utils.activation import get_activation_module
import torch.nn as nn
import torch
import math


class CVAEEncoder(BaseComponent):
    def __init__(self, feature_dim, class_dim, encoder_fc_dim, latent_dim, act=nn.ReLU()):
        super(CVAEEncoder, self).__init__()
        
        # q(z|x,c)
        fc_layers = []
        encoder_fc_dim = [feature_dim + class_dim] + encoder_fc_dim
        # encoder_fc_dim.append(latent_dim)
        for i in range(1, len(encoder_fc_dim)):
            fc = nn.Linear(encoder_fc_dim[i - 1], encoder_fc_dim[i])
            fc_layers.append(fc)
            fc_layers.append(act)
        
        self.fc_layers = nn.Sequential(*fc_layers)
        self.fc_mu = nn.Linear(encoder_fc_dim[-1], latent_dim)
        self.fc_logvar = nn.Linear(encoder_fc_dim[-1], latent_dim)
        # TODO: self.c_fc_mu = nn.Embedding(num_classes, latent_dim)

    def forward(self, x, c):
        z = torch.cat([x, c], dim=-1)  # TODO: the inputs do not contain 'c' 
        
        # project feature vector to the latent space
        z = self.fc_layers(z)

        # get the mean and variance from latent space
        z_mu = self.fc_mu(z)
        z_logvar = self.fc_logvar(z)
        
        return z_mu, z_logvar
    
    
class CVAEDecoder(BaseComponent):
    def __init__(self, class_dim, feature_dim, latent_dim, decoder_fc_dim, act):
        super(CVAEDecoder, self).__init__()
        
        # p(x|z,c) likelyhood
        fc_layers = []
        decoder_fc_dim = [latent_dim + class_dim] + decoder_fc_dim + [feature_dim]
        for i in range(1, len(decoder_fc_dim)):
            fc = nn.Linear(decoder_fc_dim[i - 1], decoder_fc_dim[i])
            fc_layers.append(fc)
            if i < len(decoder_fc_dim) - 1:
                fc_layers.append(act)
            else:
                fc_layers.append(get_activation_module("sigmoid"))
            
        self.fc_layers = nn.Sequential(*fc_layers)
        
    def forward(self, z, c):
        x = torch.cat([z, c], dim=-1)
        x = self.fc_layers(x)

        return x
    

class CVAE(BaseModel):
    def __init__(
        self, 
        model_name="cvae",
        dataset_config=None,
        **kwargs
    ):
        super(CVAE, self).__init__(model_name=model_name)
        
        self.model_config = kwargs
        self.dataset_config = dataset_config or {}
        self.device = kwargs.get("device", "cpu")
        
        self.original_dim = dataset_config.get("original_dim", 28)
        self.feature_dim = dataset_config.get("feature_dim", 784)
        assert self.original_dim ** 2 == self.feature_dim, "the square of original dim of image is not equal to feature dim"
        
        self.num_classes = dataset_config.get("num_classes", 10)
        self.latent_dim = kwargs.get("latent_dim", 20)
        self.class_dim = kwargs.get("class_dim", 32)
        self.encoder_fc_dim = kwargs.get("encoder_fc_dim", [400])
        self.decoder_fc_dim = kwargs.get("decoder_fc_dim", [400])
        self.batch_size = kwargs.get("batch_size", 64)

        self.act = get_activation_module(
            kwargs.get("activation", "relu")
        )
        
        self.c_emb = nn.Embedding(self.num_classes, self.class_dim)
            
        self.encoder = CVAEEncoder(
            feature_dim=self.feature_dim, class_dim=self.class_dim, 
            latent_dim=self.latent_dim, encoder_fc_dim=self.encoder_fc_dim, act=self.act
        )
        
        self.decoder = CVAEDecoder(
            feature_dim=self.feature_dim, class_dim=self.class_dim, 
            latent_dim=self.latent_dim, decoder_fc_dim=self.decoder_fc_dim, act=self.act
        )

    def forward(self, x, c):  # origin images, condition
        assert self.feature_dim == (x.shape[-1] * x.shape[-2]), "Feature dimension must be equal to the dim of flatten image"
    
        c = self.c_emb(c)
        # flatten image
        x = x.view(-1, self.feature_dim)
        # q(z|x,c)
        z_mu, z_logvar = self.encoder(x, c)
        # reparameter trick
        z = self.reparametered_sampling(mu=z_mu, logvar=z_logvar)
        # p(x|z,c)        
        x_rec = self.decoder(z, c)
        
        return x_rec, z_mu, z_logvar

    def reparametered_sampling(self, mu, logvar):
        epsilon = torch.randn_like(mu, dtype=torch.float32, device=self.device)
        z = mu + torch.exp(logvar * 0.5) * epsilon
        
        return z
    
    def inference(self, x, c):
        c = self.c_emb(c)
        
        if x is None:
            # generate only based c
            z = torch.randn((c.shape[0], self.latent_dim), dtype=torch.float32, device=self.device)
            x_rec = self.decoder(z, c)
            
            return x_rec
        else:
            # generate based x, c
            # flatten image
            x = x.view(-1, self.feature_dim)
            # q(z|x,c)
            z_mu, z_logvar = self.encoder(x, c)
            # reparameter trick
            z = self.reparametered_sampling(mu=z_mu, logvar=z_logvar)
            # p(x|z,c)        
            x_rec = self.decoder(z, c)
            
            return x_rec, z_mu, z_logvar
