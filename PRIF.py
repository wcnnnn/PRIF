import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torchvision.ops import DeformConv2d as TVDeformConv2d
    _HAS_TV_DCN = True
except Exception:
    TVDeformConv2d = None
    _HAS_TV_DCN = False


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x) + x


class PANexus(nn.Module):
    def __init__(self, in_channels):
        super(PANexus, self).__init__()
        self.proj_conv = nn.Conv2d(in_channels, in_channels, 1)
        self.fuse_conv = nn.Conv2d(in_channels * 4, in_channels, 1)
        self.relu = nn.ReLU(inplace=True)
        self.path_down_viz, self.path_up_viz, self.path_right_viz, self.path_left_viz = None, None, None, None

    def forward(self, x, vis=False):
        x_proj = self.relu(self.proj_conv(x))

        path_down = torch.cumsum(x_proj, dim=2)
        path_up = torch.flip(torch.cumsum(torch.flip(x_proj, dims=[2]), dim=2), dims=[2])
        path_right = torch.cumsum(x_proj, dim=3)
        path_left = torch.flip(torch.cumsum(torch.flip(x_proj, dims=[3]), dim=3), dims=[3])

        aggregated_paths = torch.cat([path_down, path_up, path_right, path_left], dim=1)
        
        global_context = self.relu(self.fuse_conv(aggregated_paths))
        
        if vis:
            viz_data = {
                'path_down': path_down,
                'path_up': path_up,
                'path_right': path_right,
                'path_left': path_left
            }
            return global_context, viz_data
        
        return global_context, None


class PRIFBlock(nn.Module):
    def __init__(self, ch_in, ch_out, depth=1, k=3):
        super(PRIFBlock, self).__init__()
        self.block = nn.Sequential(
            *[nn.Sequential(
                Residual(nn.Sequential(
                    nn.Conv2d(ch_in, ch_in, kernel_size=(k, k), groups=ch_in, padding=(k // 2, k // 2)),
                    nn.GELU(),
                    nn.BatchNorm2d(ch_in)
                )),
                nn.Conv2d(ch_in, ch_in * 4, kernel_size=(1, 1)),
                nn.GELU(),
                nn.BatchNorm2d(ch_in * 4),
                nn.Conv2d(ch_in * 4, ch_in, kernel_size=(1, 1)),
                nn.GELU(),
                nn.BatchNorm2d(ch_in)
            ) for i in range(depth)]
        )
        self.global_branch = PANexus(ch_in)
        self.fusion = nn.Conv2d(ch_in * 2, ch_in, 1)
        self.up = conv_block(ch_in, ch_out)

    def forward(self, x, vis=False):
        local_features = self.block(x)
        global_features, panexus_viz = self.global_branch(x, vis=vis)
        fused = self.fusion(torch.cat([local_features, global_features], dim=1))
        out = self.up(fused + x)

        if vis:
            return out, {'panexus': panexus_viz}
        return out, None


class conv_block(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(conv_block, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_in, kernel_size=3, stride=1, padding=1, groups=ch_in, bias=False),
            nn.BatchNorm2d(ch_in),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_in, ch_out, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.conv(x)
        return x


class up_conv(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(up_conv, self).__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(ch_in, ch_in, kernel_size=3, stride=1, padding=1, groups=ch_in, bias=False),
            nn.BatchNorm2d(ch_in),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_in, ch_out, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.up(x)
        return x


class fusion_conv(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(fusion_conv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_in, kernel_size=3, stride=1, padding=1, groups=2, bias=True),
            nn.GELU(),
            nn.BatchNorm2d(ch_in),
            nn.Conv2d(ch_in, ch_out * 4, kernel_size=(1, 1)),
            nn.GELU(),
            nn.BatchNorm2d(ch_out * 4),
            nn.Conv2d(ch_out * 4, ch_out, kernel_size=(1, 1)),
            nn.GELU(),
            nn.BatchNorm2d(ch_out)
        )

    def forward(self, x):
        x = self.conv(x)
        return x


class BCAF_Module(nn.Module):
    def __init__(self, channels_a, channels_b, reduction=8):
        super().__init__()
        
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.channel_mlp_A = nn.Sequential(
            nn.Conv2d(channels_a, channels_a // reduction, 1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels_a // reduction, channels_a, 1, padding=0, bias=False)
        )
        self.channel_mlp_B = nn.Sequential(
            nn.Conv2d(channels_b, channels_b // reduction, 1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels_b // reduction, channels_b, 1, padding=0, bias=False)
        )

        self.spatial_conv_A = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.spatial_conv_B = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        
        self.sigmoid = nn.Sigmoid()

    def forward(self, x_a, x_b, vis=False):
        c_attn_for_B = self.channel_mlp_A(self.gap(x_a))
        avg_out_A = torch.mean(x_a, dim=1, keepdim=True)
        max_out_A, _ = torch.max(x_a, dim=1, keepdim=True)
        s_attn_for_B_raw = self.spatial_conv_A(torch.cat([avg_out_A, max_out_A], dim=1))
        
        c_attn_for_B_sig = self.sigmoid(c_attn_for_B)
        s_attn_for_B_sig = self.sigmoid(s_attn_for_B_raw)
        x_b_guided = x_b * c_attn_for_B_sig * s_attn_for_B_sig
        
        c_attn_for_A = self.channel_mlp_B(self.gap(x_b))
        avg_out_B = torch.mean(x_b, dim=1, keepdim=True)
        max_out_B, _ = torch.max(x_b, dim=1, keepdim=True)
        s_attn_for_A_raw = self.spatial_conv_B(torch.cat([avg_out_B, max_out_B], dim=1))

        c_attn_for_A_sig = self.sigmoid(c_attn_for_A)
        s_attn_for_A_sig = self.sigmoid(s_attn_for_A_raw)
        x_a_guided = x_a * c_attn_for_A_sig * s_attn_for_A_sig
        
        if vis:
            viz_data = {
                'c_attn_for_B': c_attn_for_B_sig,
                's_attn_for_B': s_attn_for_B_sig,
                'c_attn_for_A': c_attn_for_A_sig,
                's_attn_for_A': s_attn_for_A_sig
            }
            return x_a_guided, x_b_guided, viz_data
        
        return x_a_guided, x_b_guided, None


class PrototypicalUncertaintyDisentanglement(nn.Module):
    def __init__(self, num_sources=3, num_prototypes=8, embedding_dim=64):
        super().__init__()
        self.num_prototypes = num_prototypes

        self.encoder = nn.Sequential(
            nn.Conv2d(num_sources, embedding_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embedding_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(embedding_dim // 2, embedding_dim, kernel_size=1, bias=False),
        )

        self.prototypes = nn.Parameter(torch.randn(num_prototypes, embedding_dim))

        self.severity_weights = nn.Parameter(torch.randn(num_prototypes))

    def forward(self, uncertainty_maps, vis=False):
        x = torch.cat(uncertainty_maps, dim=1)
        
        features = self.encoder(x)
        N, C, H, W = features.shape

        features_flat = features.view(N, C, H * W).permute(0, 2, 1)
        
        dists = torch.cdist(features_flat, self.prototypes, p=2.0)
        
        assignment_flat = F.softmax(-dists, dim=2)
        
        assignment_map = assignment_flat.permute(0, 2, 1).view(N, self.num_prototypes, H, W)

        sev_weights_reshaped = self.severity_weights.view(1, self.num_prototypes, 1, 1)
        guidance_map = torch.sum(assignment_map * sev_weights_reshaped, dim=1, keepdim=True)

        return_dict = {
            'guidance_map': guidance_map,
            'assignment_map': assignment_map
        }

        if vis:
            return_dict['visualizations'] = {
                'embedded_features': features,
                'distances': dists.permute(0, 2, 1).view(N, self.num_prototypes, H, W)
            }

        return return_dict


class LearnableSteerableFilterBank(nn.Module):
    def __init__(self, num_filters=8):
        super().__init__()
        self.num_filters = num_filters
        self.filter = nn.Conv2d(in_channels=1, out_channels=self.num_filters, kernel_size=3, stride=1, padding=1, bias=False)

        k0 = torch.tensor([[ 1,  1,  1], [ 1, -2,  1], [-1, -1, -1]], dtype=torch.float32)
        k1 = torch.tensor([[ 1,  1,  1], [-1, -2,  1], [-1, -1,  1]], dtype=torch.float32)
        k2 = torch.tensor([[-1,  1,  1], [-1, -2,  1], [-1,  1,  1]], dtype=torch.float32)
        k3 = torch.tensor([[-1, -1,  1], [-1, -2,  1], [ 1,  1,  1]], dtype=torch.float32)
        k4 = torch.tensor([[-1, -1, -1], [ 1, -2,  1], [ 1,  1,  1]], dtype=torch.float32)
        k5 = torch.tensor([[ 1, -1, -1], [ 1, -2, -1], [ 1,  1,  1]], dtype=torch.float32)
        k6 = torch.tensor([[ 1,  1, -1], [ 1, -2, -1], [ 1,  1, -1]], dtype=torch.float32)
        k7 = torch.tensor([[ 1,  1,  1], [ 1, -2, -1], [ 1, -1, -1]], dtype=torch.float32)
        
        kernels = torch.stack([k0, k1, k2, k3, k4, k5, k6, k7], dim=0).unsqueeze(1)
        self.filter.weight = nn.Parameter(kernels)

    def forward(self, img):
        responses = self.filter(img)
        abs_responses = torch.abs(responses)
        max_response, _ = torch.max(abs_responses, dim=1, keepdim=True)
        return max_response

class ConvStructuralMagnitude(nn.Module):
    def __init__(self, num_filters: int = 8, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(1, num_filters, kernel_size=kernel_size, stride=1, padding=padding, bias=False)
        nn.init.kaiming_normal_(self.conv.weight, nonlinearity='linear')

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        responses = self.conv(img)
        abs_responses = torch.abs(responses)
        max_response, _ = torch.max(abs_responses, dim=1, keepdim=True)
        return max_response

class DCNStructuralMagnitude(nn.Module):
    def __init__(self, num_filters: int = 8, kernel_size: int = 3):
        super().__init__()
        self.available = _HAS_TV_DCN
        self.kernel_size = kernel_size
        self.num_filters = num_filters
        padding = kernel_size // 2
        self.offset_conv = nn.Conv2d(1, 2 * kernel_size * kernel_size, kernel_size=3, padding=1, bias=True)
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)
        self.dcn = TVDeformConv2d(1, num_filters, kernel_size=kernel_size, stride=1, padding=padding, bias=False)
        nn.init.kaiming_normal_(self.dcn.weight, nonlinearity='linear')
       

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        offset = self.offset_conv(img)
        responses = self.dcn(img, offset)
        abs_responses = torch.abs(responses)
        max_response, _ = torch.max(abs_responses, dim=1, keepdim=True)
        return max_response


class SurveyorHead(nn.Module):
    def __init__(self, n_classes=1, dims=[8, 16, 32, 64, 128]):
        super().__init__()
        self.Up5 = up_conv(ch_in=dims[4], ch_out=dims[3])
        self.Up_conv5 = fusion_conv(ch_in=dims[3] * 2, ch_out=dims[3])
        self.Up4 = up_conv(ch_in=dims[3], ch_out=dims[2])
        self.Up_conv4 = fusion_conv(ch_in=dims[2] * 2, ch_out=dims[2])
        self.Up3 = up_conv(ch_in=dims[2], ch_out=dims[1])
        self.Up_conv3 = fusion_conv(ch_in=dims[1] * 2, ch_out=dims[1])
        self.outc = nn.Conv2d(dims[1], n_classes, kernel_size=1)

    def forward(self, x5, x4, x3, x2):
        d5 = self.Up5(x5)
        d5 = torch.cat((x4, d5), dim=1)
        d5 = self.Up_conv5(d5)

        d4 = self.Up4(d5)
        d4 = torch.cat((x3, d4), dim=1)
        d4 = self.Up_conv4(d4)

        d3 = self.Up3(d4)
        d3 = torch.cat((x2, d3), dim=1)
        d3 = self.Up_conv3(d3)
        
        logits = self.outc(d3)
        return logits


class PRIF(nn.Module):
    def __init__(self, input_channel=3, n_classes=1, dims=[16, 32, 128, 160, 256], depths=[1, 1, 1, 3, 1], kernels=[3, 3, 7, 7, 7],
                 structural_mode: str = 'lsfb', num_structural_filters: int = 8, structural_kernel_size: int = 3,
                 num_prototypes: int = 8, uncertainty_embedding_dim: int = 64, vis: bool = False,
                 self_rectification_mode: str = 'feature_gate', **kwargs):
        super(PRIF, self).__init__()
        self.n_classes = n_classes
        self.vis = vis
        self.self_rectification_mode = self_rectification_mode
        assert self_rectification_mode in ['feature_gate', 'loss_weight'], \
            "self_rectification_mode must be 'feature_gate' or 'loss_weight'"

        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.stem = conv_block(ch_in=input_channel, ch_out=dims[0])
        self.encoder1 = PRIFBlock(ch_in=dims[0], ch_out=dims[0], depth=depths[0], k=kernels[0])
        self.encoder2 = PRIFBlock(ch_in=dims[0], ch_out=dims[1], depth=depths[1], k=kernels[1])
        self.encoder3 = PRIFBlock(ch_in=dims[1], ch_out=dims[2], depth=depths[2], k=kernels[2])
        self.encoder4 = PRIFBlock(ch_in=dims[2], ch_out=dims[3], depth=depths[3], k=kernels[3])
        self.encoder5 = PRIFBlock(ch_in=dims[3], ch_out=dims[4], depth=depths[4], k=kernels[4])
        self.Up5 = up_conv(ch_in=dims[4], ch_out=dims[3])
        self.BCAF5 = BCAF_Module(dims[3], dims[3])
        self.Up_conv5 = fusion_conv(ch_in=dims[3] * 2, ch_out=dims[3])
        self.Up4 = up_conv(ch_in=dims[3], ch_out=dims[2])
        self.BCAF4 = BCAF_Module(dims[2], dims[2])
        self.Up_conv4 = fusion_conv(ch_in=dims[2] * 2, ch_out=dims[2])
        self.Up3 = up_conv(ch_in=dims[2], ch_out=dims[1])
        self.BCAF3 = BCAF_Module(dims[1], dims[1])
        self.Up_conv3 = fusion_conv(ch_in=dims[1] * 2, ch_out=dims[1])
        self.Up2 = up_conv(ch_in=dims[1], ch_out=dims[0])
        self.BCAF2 = BCAF_Module(dims[0], dims[0])
        self.Up_conv2 = fusion_conv(ch_in=dims[0] * 2, ch_out=dims[0])
        self.Conv_1x1 = nn.Conv2d(dims[0], n_classes, kernel_size=1, stride=1, padding=0)

        self.scout_head = SurveyorHead(n_classes, dims)
        self.lsfb = LearnableSteerableFilterBank(num_filters=num_structural_filters)
        self.conv_structural = ConvStructuralMagnitude(num_filters=num_structural_filters,
                                                       kernel_size=structural_kernel_size)
        self.dcn_structural = DCNStructuralMagnitude(num_filters=num_structural_filters,
                                                     kernel_size=structural_kernel_size)
        self.structural_mode = structural_mode
        
        self.pud_module = PrototypicalUncertaintyDisentanglement(
            num_sources=3,
            num_prototypes=num_prototypes,
            embedding_dim=uncertainty_embedding_dim
        )

        self.structural_head = nn.Conv2d(dims[0], 1, kernel_size=1, bias=False)


    def set_structural_mode(self, mode: str):
        assert mode in {'lsfb', 'conv', 'dcn'}, "structural_mode must be 'lsfb', 'conv' or 'dcn'"
        self.structural_mode = mode

    def get_structural_uncertainty(self, x):
        x_proj = self.structural_head(x)
        if self.structural_mode == 'lsfb':
            grads = self.lsfb(x_proj)
        elif self.structural_mode == 'conv':
            grads = self.conv_structural(x_proj)
        elif self.structural_mode == 'dcn':
            grads = self.dcn_structural(x_proj)
        else:
            raise ValueError("Invalid structural_mode. Choose from {'lsfb', 'conv', 'dcn'}.")
        return F.normalize(grads.view(grads.shape[0], -1), p=2, dim=1).view_as(grads)

    def forward(self, x, teacher_logits=None, **kwargs):
        visualizations = {}

        x1_ = self.stem(x)
        x1, x1_viz = self.encoder1(x1_, vis=self.vis)
        x2_ = self.Maxpool(x1)
        x2, x2_viz = self.encoder2(x2_, vis=self.vis)
        x3_ = self.Maxpool(x2)
        x3, x3_viz = self.encoder3(x3_, vis=self.vis)
        x4_ = self.Maxpool(x3)
        x4, x4_viz = self.encoder4(x4_, vis=self.vis)
        x5_ = self.Maxpool(x4)
        x5, x5_viz = self.encoder5(x5_, vis=self.vis)

        if self.vis:
            visualizations['encoder'] = {
                'x1': x1_viz, 'x2': x2_viz, 'x3': x3_viz, 'x4': x4_viz, 'x5': x5_viz
            }

        scout_logits = self.scout_head(x5, x4, x3, x2)

        scout_evidence = F.softplus(scout_logits)
        alpha = scout_evidence + 1
        S = torch.sum(alpha, dim=1, keepdim=True)
        U_epistemic_coarse = self.n_classes / S.clamp(min=1e-8)
        U_epistemic = F.interpolate(U_epistemic_coarse, size=x1.shape[2:], mode='bilinear', align_corners=False)
        U_structural = self.get_structural_uncertainty(x1)
        
        uncertainty_maps_input = []
        if teacher_logits is not None:
            scout_logits_up = F.interpolate(scout_logits, size=teacher_logits.shape[2:], mode='bilinear', align_corners=False)
            U_divergence = F.kl_div(F.log_softmax(scout_logits_up, dim=1), F.softmax(teacher_logits.detach(), dim=1), reduction='none').sum(dim=1, keepdim=True)
            U_divergence_normalized = F.normalize(U_divergence.view(U_divergence.shape[0], -1), p=2, dim=1).view_as(U_divergence)
            U_divergence_resized = F.interpolate(U_divergence_normalized, size=x1.shape[2:], mode='bilinear', align_corners=False)
            uncertainty_maps_input = [U_epistemic, U_structural, U_divergence_resized]
        else:
            zeros = torch.zeros_like(U_epistemic)
            uncertainty_maps_input = [U_epistemic, U_structural, zeros]

        pud_results = self.pud_module(uncertainty_maps_input, vis=self.vis)
        guidance_map = pud_results['guidance_map']
        assignment_map = pud_results['assignment_map']
        if self.vis and 'visualizations' in pud_results:
            visualizations['pud'] = pud_results['visualizations']

        if self.self_rectification_mode == 'feature_gate':
            gated_x4 = x4 * (1 + F.interpolate(guidance_map, size=x4.shape[2:], mode='bilinear', align_corners=False))
            gated_x3 = x3 * (1 + F.interpolate(guidance_map, size=x3.shape[2:], mode='bilinear', align_corners=False))
            gated_x2 = x2 * (1 + F.interpolate(guidance_map, size=x2.shape[2:], mode='bilinear', align_corners=False))
            gated_x1 = x1 * (1 + F.interpolate(guidance_map, size=x1.shape[2:], mode='bilinear', align_corners=False))
        else:
            gated_x4, gated_x3, gated_x2, gated_x1 = x4, x3, x2, x1

        d5 = self.Up5(x5)
        diffY = gated_x4.size()[2] - d5.size()[2]
        diffX = gated_x4.size()[3] - d5.size()[3]
        d5 = F.pad(d5, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        gated_x4_guided, d5_guided, bcaf5_viz = self.BCAF5(gated_x4, d5, vis=self.vis)
        d5 = torch.cat((gated_x4_guided, d5_guided), dim=1)
        d5 = self.Up_conv5(d5)

        d4 = self.Up4(d5)
        diffY = gated_x3.size()[2] - d4.size()[2]
        diffX = gated_x3.size()[3] - d4.size()[3]
        d4 = F.pad(d4, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        gated_x3_guided, d4_guided, bcaf4_viz = self.BCAF4(gated_x3, d4, vis=self.vis)
        d4 = torch.cat((gated_x3_guided, d4_guided), dim=1)
        d4 = self.Up_conv4(d4)

        d3 = self.Up3(d4)
        diffY = gated_x2.size()[2] - d3.size()[2]
        diffX = gated_x2.size()[3] - d3.size()[3]
        d3 = F.pad(d3, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        gated_x2_guided, d3_guided, bcaf3_viz = self.BCAF3(gated_x2, d3, vis=self.vis)
        d3 = torch.cat((gated_x2_guided, d3_guided), dim=1)
        d3 = self.Up_conv3(d3)

        d2 = self.Up2(d3)
        diffY = gated_x1.size()[2] - d2.size()[2]
        diffX = gated_x1.size()[3] - d2.size()[3]
        d2 = F.pad(d2, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        gated_x1_guided, d2_guided, bcaf2_viz = self.BCAF2(gated_x1, d2, vis=self.vis)
        d2 = torch.cat((gated_x1_guided, d2_guided), dim=1)
        d2 = self.Up_conv2(d2)
        final_logits = self.Conv_1x1(d2)

        if self.vis:
            visualizations['decoder'] = {
                'bcaf5': bcaf5_viz, 'bcaf4': bcaf4_viz, 'bcaf3': bcaf3_viz, 'bcaf2': bcaf2_viz
            }

        output = {'final_logits': final_logits, 'scout_logits': scout_logits, 'guidance_map': guidance_map}

        if not self.training:
            output['assignment_map'] = assignment_map
        
        if self.vis:
            output['visualizations'] = visualizations
            output['U_epistemic'] = uncertainty_maps_input[0]
            output['U_structural'] = uncertainty_maps_input[1]
            output['U_divergence'] = uncertainty_maps_input[2]

            if teacher_logits is None:
                scout_logits_up = F.interpolate(scout_logits, size=final_logits.shape[2:], mode='bilinear', align_corners=False)
                
                u_divergence_vis = F.kl_div(
                    F.log_softmax(scout_logits_up, dim=1),
                    F.softmax(final_logits.detach(), dim=1),
                    reduction='none'
                ).sum(dim=1, keepdim=True)

                u_divergence_vis_normalized = F.normalize(u_divergence_vis.view(u_divergence_vis.shape[0], -1), p=2, dim=1).view_as(u_divergence_vis)
                u_divergence_vis_resized = F.interpolate(u_divergence_vis_normalized, size=x1.shape[2:], mode='bilinear', align_corners=False)
                
                output['U_divergence'] = u_divergence_vis_resized

        return output



def prif(dims=[8, 16, 32, 64, 128], depths=[1, 1, 1, 1, 1], kernels=[3, 3, 7, 7, 9]):
    return PRIF(dims=dims, depths=depths, kernels=kernels)
