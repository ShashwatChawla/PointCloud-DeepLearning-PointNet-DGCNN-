import torch
import torch.nn as nn
import torch.nn.functional as F

# ------ TO DO ------
class cls_model(nn.Module):
    def __init__(self, num_classes=3):
        super(cls_model, self).__init__()
        
        # Similar to PointNet Architecture
        self.encoder = torch.nn.Sequential(
                torch.nn.Conv1d(3, 64, 1),
                torch.nn.BatchNorm1d(64),
                torch.nn.ReLU(),

                torch.nn.Conv1d(64, 64, 1),
                torch.nn.BatchNorm1d(64), 
                torch.nn.ReLU(), 

                torch.nn.Conv1d(64, 128, 1),
                torch.nn.BatchNorm1d(128),
                torch.nn.ReLU(),

                torch.nn.Conv1d(128, 1024, 1),
                torch.nn.BatchNorm1d(1024),
                torch.nn.ReLU()
        )

        self.decoder = torch.nn.Sequential(
                torch.nn.Linear(1024, 512),
                torch.nn.BatchNorm1d(512),
                torch.nn.ReLU(),

                torch.nn.Linear(512, 256),
                torch.nn.BatchNorm1d(256),
                torch.nn.ReLU(),

                torch.nn.Linear(256, num_classes)
        )

    def forward(self, points):
        '''
        points: tensor of size (B, N, 3)
                , where B is batch size and N is the number of points per object (N=10000 by default)
        output: tensor of size (B, num_classes)
        '''
        # conv1d expects (B, C_in, N)
        pts = points.permute(0, 2, 1)                   #(B, 3, N) 
        feats = self.encoder(pts)                       #(B, 1024, N)
        # Max pooling accross num of values
        feats = torch.max(feats, 2, keepdim = True)[0]  #(B, 1024)
        feats = feats.view(-1, 1024) 
        output = self.decoder(feats)

        return output        



# ------ TO DO ------
class seg_model(nn.Module):
    def __init__(self, num_seg_classes = 6):
        super(seg_model, self).__init__()

        self.num_seg_classes = num_seg_classes

        self.local_encoder = torch.nn.Sequential(
                torch.nn.Conv1d(3, 64, 1),
                torch.nn.BatchNorm1d(64),
                torch.nn.ReLU(),

                torch.nn.Conv1d(64, 64, 1),
                torch.nn.BatchNorm1d(64),
                torch.nn.ReLU()
        )

        self.global_encoder = torch.nn.Sequential(
                torch.nn.Conv1d(64, 128, 1),
                torch.nn.BatchNorm1d(128),
                torch.nn.ReLU(),

                torch.nn.Conv1d(128, 1024, 1),
                torch.nn.BatchNorm1d(1024),
                torch.nn.ReLU()
        )

        self.decoder = torch.nn.Sequential(
                torch.nn.Conv1d(1088, 512, 1),  # 64 + 1024 global + local
                torch.nn.BatchNorm1d(512),
                torch.nn.ReLU(),

                torch.nn.Conv1d(512, 256, 1),
                torch.nn.BatchNorm1d(256),
                torch.nn.ReLU(),

                torch.nn.Conv1d(256, 128, 1),
                torch.nn.BatchNorm1d(128),
                torch.nn.ReLU(),

                torch.nn.Conv1d(128, num_seg_classes, 1) # per-point class logits
        )

        
    def forward(self, points):
        '''
        points: tensor of size (B, N, 3)
                , where B is batch size and N is the number of points per object (N=10000 by default)
        output: tensor of size (B, N, num_seg_classes)
        '''
        num_pts = points.shape[1]
        # conv1d expects (B, C_in, N)
        pts = points.permute(0, 2, 1)

        # Encoder (local + global)
        local_feats  = self.local_encoder(pts)
        global_feats = self.global_encoder(local_feats)
        # Max pooling accross num of values
        global_feats = torch.max(global_feats, 2, keepdim=True)[0]      #(B, 1024, 1)
        # Replicate same global feature vector accross every point
        global_feats = global_feats.expand(pts.shape[0], 1024, num_pts) #(B, 1024, N)
        concat_feats = torch.cat([local_feats, global_feats], dim = 1) # (B, 3 + 1024, N)
        # Decoder
        out = self.decoder(concat_feats)
        return out.permute(0, 2, 1)

def knn(x, k):
    # x: (B, D, N)
    B, D, N = x.size()
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = xx + xx.transpose(2, 1) - 2 * torch.matmul(x.transpose(2, 1), x)
    
    _, idx = pairwise_distance.topk(k=k, dim=-1, largest=False, sorted=False)
    return idx # Return indices of k nearest neighbors
    
def get_graph_feature(x, args, k=20, idx=None):
    # x: (B, D, N)
    B, D, N = x.size()

    if idx is None:
        idx = knn(x, k=k)  # (B, N, k)

    device = args.device
    idx_base = torch.arange(0, B, device=device).view(-1, 1, 1) * N
    idx = idx + idx_base
    idx = idx.view(-1)

    x = x.transpose(2, 1).contiguous()   # (B, N, D)
    feature = x.view(B * N, -1)[idx, :]  # (B*N*k, D)
    feature = feature.view(B, N, k, D)   # (B, N, k, D)
    
    x = x.view(B, N, 1, D).repeat(1, 1, k, 1)  # (B, N, k, D)

    # Edge feature: [x_j - x_i || x_i]
    feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()  # (B, 2D, N, k)
    return feature


class EdgeConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2)
        )

    def forward(self, x, args, k):
        edge_feat = get_graph_feature(x, args, k=k)  # (B, 2C, N, k)
        x = self.conv(edge_feat)                     # (B, C_out, N, k)
        x = x.max(dim=-1)[0]                         # (B, C_out, N)
        return x


class DGCNN(nn.Module):
    def __init__(self, args, output_channels=40):
        super().__init__()
        self.args = args
        self.k = 20
        self.emb_dims = 1024
        dropout = 0.5

        self.edgeconv1 = EdgeConvBlock(3, 64)
        self.edgeconv2 = EdgeConvBlock(64, 64)
        self.edgeconv3 = EdgeConvBlock(64, 128)
        self.edgeconv4 = EdgeConvBlock(128, 256)

        self.conv5 = nn.Sequential(
            nn.Conv1d(512, self.emb_dims, kernel_size=1, bias=False),
            nn.BatchNorm1d(self.emb_dims),
            nn.LeakyReLU(negative_slope=0.2)
        )

        self.classifier = nn.Sequential(
            nn.Linear(self.emb_dims * 2, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Dropout(p=dropout),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Dropout(p=dropout),

            nn.Linear(256, output_channels)
        )

    def forward(self, x):
        # x: (B, N, 3)
        x = x.permute(0, 2, 1)  # (B, 3, N)

        x1 = self.edgeconv1(x, self.args, self.k)  # (B, 64, N)
        x2 = self.edgeconv2(x1, self.args, self.k) # (B, 64, N)
        x3 = self.edgeconv3(x2, self.args, self.k) # (B, 128, N)
        x4 = self.edgeconv4(x3, self.args, self.k) # (B, 256, N)

        x = torch.cat((x1, x2, x3, x4), dim=1)  # (B, 512, N)
        x = self.conv5(x)                      # (B, 1024, N)

        # Global Pooling
        x_max = F.adaptive_max_pool1d(x, 1).view(x.size(0), -1)
        x_avg = F.adaptive_avg_pool1d(x, 1).view(x.size(0), -1)
        x = torch.cat((x_max, x_avg), dim=1)   # (B, 2048)

        out = self.classifier(x)               # (B, output_channels)
        return out