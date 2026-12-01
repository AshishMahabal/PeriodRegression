"""Verbatim copy of LSTMFeatureExtractor and LSTM_DUAL from lightPred/nn/models.py (Kamai & Perets 2025),
without that file's unused imports (classical_analysis needs statsmodels; swin is unused here)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class LSTMFeatureExtractor(nn.Module):
    def __init__(self, seq_len=1024, hidden_size=256, num_layers=5, num_classes=4,
                 in_channels=1, channels=256, dropout=0.2, kernel_size=4 ,stride=4, image=False):
        super(LSTMFeatureExtractor, self).__init__()
        self.seq_len = seq_len
        self.in_channels = in_channels
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.image = image
        self.stride = stride
        self.t_features = self.seq_len//self.stride
        print("image: ", image)
        # self.conv = Conv2dSubampling(in_channels=in_channels, out_channels=channels)
        if not image:
            self.conv1 = nn.Conv1d(in_channels=in_channels, out_channels=channels, kernel_size=kernel_size, padding='same', stride=1)
            self.pool = nn.MaxPool1d(kernel_size=stride)
            self.skip = nn.Conv1d(in_channels=in_channels, out_channels=channels, kernel_size=1, padding=0, stride=stride)
            self.drop = nn.Dropout1d(p=dropout)
            self.batchnorm1 = nn.BatchNorm1d(channels)
        else:
            self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=channels, kernel_size=kernel_size, padding='same', stride=1)
            self.pool = nn.MaxPool2d(kernel_size=stride)
            self.skip = nn.Conv2d(in_channels=in_channels, out_channels=channels, kernel_size=1, padding=0, stride=stride)
            self.drop = nn.Dropout2d(p=dropout)
            self.batchnorm1 = nn.BatchNorm2d(channels)        
        # self.conv_pre = nn.Sequential(
        #                         ConvBlock(in_channels,channels//8, kernel_size=9, stride=1, padding='same', dropout=dropout),
        #                         ConvBlock(channels//8,channels//4, kernel_size=15, stride=1, padding='same', dropout=dropout),
        #                         ConvBlock(channels//4,channels//2, kernel_size=25, stride=1, padding='same', dropout=dropout))
        # self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=kernel_size, padding=1, stride=2)
        # self.conv3 = nn.Conv1d(in_channels=128, out_channels=channels, kernel_size=kernel_size, padding=1, stride=4)
        
        self.lstm = nn.LSTM(channels, hidden_size, num_layers=num_layers, batch_first=True, bidirectional=True, dropout=dropout)
       
        self.activation = nn.GELU()
        self.num_features = self._out_shape()
        self.output_dim = self.num_features

    def _out_shape(self) -> int:
        """
        Calculates the number of extracted features going into the the classifier part.
        :return: Number of features.
        """
        # Make sure to not mess up the random state.
        rng_state = torch.get_rng_state()
        # try:
        # print("calculating out shape")
        if not self.image:
            dummy_input = torch.randn(2,self.in_channels, self.seq_len)
        else:
            dummy_input = torch.randn(2,self.in_channels, self.seq_len, self.seq_len)
        # dummy_input = torch.randn(2,self.seq_len, self.in_channels)
        input_length = torch.ones(2, dtype=torch.int64)*self.seq_len
        # print("dummy_input: ", dummy_input.shape)
        # x = self.conv_pre(dummy_input)
        x = self.drop(self.pool(self.activation(self.batchnorm1(self.conv1(dummy_input)))))
        # x = self.conv(dummy_input, input_length)
        x = x.view(x.shape[0], x.shape[1], -1).swapaxes(1,2)
        x_f,(h_f,_) = self.lstm(x)
        h_f = h_f.transpose(0,1).transpose(1,2)
        h_f = h_f.reshape(h_f.shape[0], -1)
        # print("finished")
        return h_f.shape[1] 
        # finally:
        #     torch.set_rng_state(rng_state)

    def forward(self, x, return_cell=False):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        elif len(x.shape) == 3 and x.shape[-1] == 1:
            x = x.transpose(-1,-2)
        # if len(x.shape) == 2:
        #     x = x.unsqueeze(-1)
        # elif len(x.shape) == 3 and x.shape[1] == 1:
        #     x = x.transpose(-1,-2)
        # input_length = torch.ones(x.shape[0], dtype=torch.int64)*self.seq_len
        # x = self.conv(x, input_length)
        skip = self.skip(x)
        x = self.drop(self.pool(self.activation(self.batchnorm1(self.conv1(x)))))
        x = x + skip[:, :, :x.shape[-1]] # [B, C, L//stride]
        x = x.view(x.shape[0], x.shape[1], -1).swapaxes(1,2) # [B, L//stride, C]
        x_f,(h_f,c_f) = self.lstm(x) # [B, L//stride, 2*hidden_size], [B, 2*num_layers, hidden_size], [B, 2*num_layers, hidden_size
        if return_cell:
            return x_f, h_f, c_f
        h_f = h_f.transpose(0,1).transpose(1,2)
        h_f = h_f.reshape(h_f.shape[0], -1)
        return h_f
    
class LSTM(nn.Module):
    def __init__(self, seq_len=1024, hidden_size=64, num_layers=5, num_classes=4,
                 in_channels=1, predict_size=128, channels=256, dropout=0.35, kernel_size=4,stride=4, image=False):
        super(LSTM, self).__init__()
        self.activation = nn.GELU()
        self.feature_extractor = LSTMFeatureExtractor(seq_len=seq_len, hidden_size=hidden_size, num_layers=num_layers, num_classes=num_classes,in_channels=in_channels,
                                                      channels=channels, dropout=dropout, kernel_size=kernel_size,
                                                      image=image)
        self.num_classes = num_classes
        self.out_shape = self.feature_extractor.num_features
        self.predict_size = predict_size
        self.fc1 = nn.Linear(self.out_shape, predict_size)
        self.fc2 = nn.Linear(predict_size, num_classes)
        # self.fc3 = nn.Linear(predict_size, num_classes)

    def forward(self, x):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        
        h_f = self.feature_extractor(x)
        out = self.fc2(self.activation(self.fc1(h_f)))
        # out2 = self.fc3(self.fc1(x_f))
        return out

class LSTM_ATTN(LSTM):
    def __init__(self, **kwargs):
        super(LSTM_ATTN, self).__init__(**kwargs)
        self.fc1 = nn.Linear(self.feature_extractor.hidden_size*2, self.predict_size)
        self.fc2 = nn.Linear(self.predict_size, self.num_classes)
        # self.fc3 = nn.Linear(self.feature_extractor.hidden_size*4, self.predict_size)
        # self.fc4 = nn.Linear(self.predict_size, self.num_classes)


    def attention(self, query, keys, values):
        # Query = [BxQ]
        # Keys = [BxTxK]
        # Values = [BxTxV]
        # Outputs = a:[TxB], lin_comb:[BxV]

        # Here we assume q_dim == k_dim (dot product attention)
        scale = 1/(keys.size(-1) ** -0.5)
        query = query.unsqueeze(1) # [BxQ] -> [Bx1xQ]
        keys = keys.transpose(1,2) # [BxTxK] -> [BxKxT]
        energy = torch.bmm(query, keys) # [Bx1xQ]x[BxKxT] -> [Bx1xT]
        energy = F.softmax(energy.mul_(scale), dim=2) # scale, normalize

        linear_combination = torch.bmm(energy, values).squeeze(1) #[Bx1xT]x[BxTxV] -> [BxV]
        return linear_combination

    def forward(self, x):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)  
        x_f, h_f, c_f = self.feature_extractor(x, return_cell=True)
        c_f = torch.cat([c_f[-1], c_f[-2]], dim=1)

        values = self.attention(c_f, x_f, x_f) 
        out = self.fc2(self.activation(self.fc1(values)))
        # values = (values[...,None] + out[:,None,:]).view(out.shape[0], -1)
        # conf = self.fc4(self.activation(self.fc3(values)))
        return out

class LSTM_DUAL(nn.Module):
    def __init__(self, dual_model, encoder_dims, lstm_args, predict_size=128,
                 num_classes=4, freeze=False, ssl=False, **kwargs):
        super(LSTM_DUAL, self).__init__(**kwargs)
        # print("intializing dual model")
        # if lstm_model is not None:
        self.feature_extractor = LSTMFeatureExtractor(**lstm_args)
        self.ssl= ssl
        # self.attention = lstm_model.attention
        if freeze:
            for param in self.feature_extractor.parameters():
                param.requires_grad = False
                # for param in self.attention.parameters():
                #     param.requires_grad = False
        num_lstm_features = self.feature_extractor.hidden_size*2
        self.num_features = num_lstm_features + encoder_dims
        self.output_dim = self.num_features
        self.dual_model = dual_model
        if ssl:
            self.pred_layer = nn.Identity()
        else:
            self.pred_layer = nn.Sequential(
            nn.Linear(self.num_features, predict_size),
            nn.GELU(),
            nn.Dropout(p=0.3),
            nn.Linear(predict_size,num_classes),)

    def lstm_attention(self, query, keys, values):
        # Query = [BxQ]
        # Keys = [BxTxK]
        # Values = [BxTxV]
        # Outputs = a:[TxB], lin_comb:[BxV]

        # Here we assume q_dim == k_dim (dot product attention)
        scale = 1/(keys.size(-1) ** -0.5)
        query = query.unsqueeze(1) # [BxQ] -> [Bx1xQ]
        keys = keys.transpose(1,2) # [BxTxK] -> [BxKxT]
        energy = torch.bmm(query, keys) # [Bx1xQ]x[BxKxT] -> [Bx1xT]
        energy = F.softmax(energy.mul_(scale), dim=2) # scale, normalize

        linear_combination = torch.bmm(energy, values).squeeze(1) #[Bx1xT]x[BxTxV] -> [BxV]
        return linear_combination
    
    def forward(self, x, x_dual=None, acf_phr=None, return_features=False):
        if x_dual is None:
            x, x_dual = x[...,0], x[...,1]
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        x, h_f, c_f = self.feature_extractor(x, return_cell=True) # [B, L//stride, 2*hidden_size], [B, 2*nlayers, hidden_szie], [B, 2*nlayers, hidden_Size]
        c_f = torch.cat([c_f[-1], c_f[-2]], dim=1) # [B, 2*hidden_szie]
        t_features = self.lstm_attention(c_f, x, x) # [B, 2*hidden_size]
        d_features, _ = self.dual_model(x_dual) # [B, encoder_dims]
        features = torch.cat([t_features, d_features], dim=1) # [B, 2*hidden_size + encoder_dims]
        out = self.pred_layer(features)
        if return_features:
            return out, features
        return out
