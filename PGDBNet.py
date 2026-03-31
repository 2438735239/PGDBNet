import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import List


# -----------------------------
# 通道归一化层
# -----------------------------
class ChannelLayerNorm(nn.Module):
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x):
        b, c, h, w = x.shape
        x_per = x.permute(0, 2, 3, 1).contiguous()  # (b, h, w, c)
        x_norm = self.norm(x_per)
        return x_norm.permute(0, 3, 1, 2).contiguous()  # (b, c, h, w)


# -----------------------------
# 动态1D卷积
# -----------------------------
class Dynamic1dConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_sizes: List[int] = [3, 5], is_horizontal=False):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.kernel_sizes = kernel_sizes
        self.is_horizontal = is_horizontal
        self.num_kernels = len(kernel_sizes)
        self.max_k = max(kernel_sizes)

        # 分组参数
        self.groups = 16
        assert self.in_ch % self.groups == 0, f"输入总通道数{self.in_ch}必须能被分组数{self.groups}整除！"
        assert self.out_ch % self.groups == 0, f"输出总通道数{self.out_ch}必须能被分组数{self.groups}整除！"

        # 动态卷积核定义
        self.convs = nn.ModuleList()
        for k in kernel_sizes:
            if is_horizontal:
                # 水平卷积：1×k
                conv = nn.Conv2d(
                    in_ch, out_ch,
                    kernel_size=(1, k),
                    padding=(0, k // 2),
                    groups=self.groups,
                    bias=False
                )
            else:
                # 垂直卷积：k×1
                conv = nn.Conv2d(
                    in_ch, out_ch,
                    kernel_size=(k, 1),
                    padding=(k // 2, 0),
                    groups=self.groups,
                    bias=False
                )
            self.convs.append(conv)

        # 动态权重生成器
        self.weight_generator = nn.Sequential(
            nn.Conv2d(in_ch + 1, in_ch // 4, kernel_size=1, bias=False),  # 融合输入特征和相位信息
            ChannelLayerNorm(in_ch // 4),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            # 输出通道 = 卷积核数量 × 输出通道数
            nn.Conv2d(in_ch // 4, self.num_kernels * self.out_ch, kernel_size=1, bias=False),
        )

        self.norm = ChannelLayerNorm(out_ch)

    def forward(self, x, phase_coherence):
        b, c, h, w = x.shape
        # 融合输入特征和相位信息
        combined = torch.cat([x, phase_coherence], dim=1)  # (b, c+1, h, w)

        # 生成权重并调整形状：(b, num_kernels*out_ch, 1, 1) → (b, num_kernels, out_ch, 1, 1)
        weights = self.weight_generator(combined)
        weights = weights.view(b, self.num_kernels, self.out_ch, 1, 1)
        weights = F.softmax(weights, dim=1)

        conv_outs = [conv(x) for conv in self.convs]

        fused = sum(w * out for w, out in zip(weights.unbind(1), conv_outs))
        return self.norm(fused)


# -----------------------------
# 方向特征交叉注意力
# -----------------------------
class DirectionCrossAttention(nn.Module):
    def __init__(self, dim, num_heads=4, axis_window=16):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim,

        self.q_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

        self.phase_mask_proj = nn.Sequential(
            nn.Conv2d(1, dim, kernel_size=1, bias=False),
            ChannelLayerNorm(dim),
            nn.Sigmoid(),
            nn.AdaptiveAvgPool2d(16)
        )

        self.out_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.norm = ChannelLayerNorm(dim)
        self.axis_window = axis_window

    def forward(self, vem_feat, hem_feat, phase_coherence):
        b, c, h, w = vem_feat.shape

        phase_mask = self.phase_mask_proj(phase_coherence)
        phase_mask = F.interpolate(phase_mask, size=(h, w), mode='bilinear', align_corners=False)

        def axis_proj(x, proj_layer):
            x_proj = proj_layer(x) * phase_mask
            x_split = x_proj.reshape(b, self.num_heads, self.head_dim, h, w)
            return x_split

        v_q = axis_proj(vem_feat, self.q_proj)
        h_k = axis_proj(hem_feat, self.k_proj)
        h_v = axis_proj(hem_feat, self.v_proj)

        h_q = axis_proj(hem_feat, self.q_proj)
        v_k = axis_proj(vem_feat, self.k_proj)
        v_v = axis_proj(vem_feat, self.v_proj)

        def axis_cross_attention(q, k, v):
            q_h = q.permute(0, 1, 3, 2, 4).reshape(b * self.num_heads * h, self.head_dim, w)
            k_h = k.permute(0, 1, 3, 2, 4).reshape(b * self.num_heads * h, self.head_dim, w)
            v_h = v.permute(0, 1, 3, 2, 4).reshape(b * self.num_heads * h, self.head_dim, w)

            attn_h = torch.bmm(q_h.transpose(1, 2), k_h) / torch.sqrt(
                torch.tensor(self.head_dim, device=q.device, dtype=torch.float32))
            attn_h = F.softmax(attn_h, dim=-1)
            out_h = torch.bmm(v_h, attn_h.transpose(1, 2))
            out_h = out_h.reshape(b, self.num_heads, h, self.head_dim, w).permute(0, 1, 3, 2, 4)

            q_v = q.permute(0, 1, 4, 2, 3).reshape(b * self.num_heads * w, self.head_dim, h)
            k_v = k.permute(0, 1, 4, 2, 3).reshape(b * self.num_heads * w, self.head_dim, h)
            v_v = v.permute(0, 1, 4, 2, 3).reshape(b * self.num_heads * w, self.head_dim, h)

            attn_v = torch.bmm(q_v.transpose(1, 2), k_v) / torch.sqrt(
                torch.tensor(self.head_dim, device=q.device, dtype=torch.float32))
            attn_v = F.softmax(attn_v, dim=-1)
            out_v = torch.bmm(v_v, attn_v.transpose(1, 2))
            out_v = out_v.reshape(b, self.num_heads, w, self.head_dim, h).permute(0, 1, 3, 4, 2)

            return (out_h + out_v) / 2

        v_attn_out = axis_cross_attention(v_q, h_k, h_v)
        h_attn_out = axis_cross_attention(h_q, v_k, v_v)

        def reshape_and_proj(attn_out, orig_feat):
            attn_out = attn_out.reshape(b, self.dim, h, w)
            attn_out = self.out_proj(attn_out)
            return self.norm(attn_out + orig_feat)

        v_attended = reshape_and_proj(v_attn_out, vem_feat)
        h_attended = reshape_and_proj(h_attn_out, hem_feat)

        return v_attended, h_attended


# -----------------------------
# 垂直方向特征提取器
# -----------------------------
class VerticalFeatureExtractor(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.in_ch = in_ch
        self.dynamic_conv = Dynamic1dConv(
            in_ch=in_ch,
            out_ch=in_ch,
            kernel_sizes=[3, 5],
            is_horizontal=False
        )

        self.projection = nn.Conv2d(in_ch, in_ch, kernel_size=1, bias=False)
        self.feed_forward = nn.Sequential(
            nn.Conv2d(in_ch, in_ch * 2, kernel_size=3, padding=1, bias=False),
            ChannelLayerNorm(in_ch * 2),
            nn.GELU(),
            nn.Conv2d(in_ch * 2, in_ch, kernel_size=1, bias=False)
        )

    def forward(self, x, phase_coherence):
        vertical_dynamic = self.dynamic_conv(x, phase_coherence)
        out = self.projection(vertical_dynamic)
        out = self.feed_forward(out)
        return out


# -----------------------------
# 水平方向特征提取器
# -----------------------------
class HorizontalFeatureExtractor(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.in_ch = in_ch
        self.dynamic_conv = Dynamic1dConv(
            in_ch=in_ch,
            out_ch=in_ch,
            kernel_sizes=[3, 5],
            is_horizontal=True
        )

        self.projection = nn.Conv2d(in_ch, in_ch, kernel_size=1, bias=False)
        self.feed_forward = nn.Sequential(
            nn.Conv2d(in_ch, in_ch * 2, kernel_size=3, padding=1, bias=False),
            ChannelLayerNorm(in_ch * 2),
            nn.GELU(),
            nn.Conv2d(in_ch * 2, in_ch, kernel_size=1, bias=False)
        )

    def forward(self, x, phase_coherence):
        horizontal_dynamic = self.dynamic_conv(x, phase_coherence)
        out = self.projection(horizontal_dynamic)
        out = self.feed_forward(out)
        return out


# -----------------------------
# 递归融合模块
# -----------------------------
class FusionBlock(nn.Module):
    def __init__(self, in_g, in_l, in_prev, out_ch, downsample=True):
        super().__init__()
        self.downsample = downsample
        self.in_g = in_g
        self.in_l = in_l
        self.in_prev = in_prev
        self.out_ch = out_ch

        ch1 = self.out_ch // 3
        ch2 = self.out_ch // 3
        ch3 = self.out_ch - ch1 - ch2

        self.g_proj = nn.Conv2d(in_g, ch1, kernel_size=1, bias=False)
        self.l_proj = nn.Conv2d(in_l, ch2, kernel_size=1, bias=False)
        self.prev_proj = nn.Conv2d(in_prev, ch3, kernel_size=1, bias=False)
        self.total_in = self.out_ch

        self.downsample_layer = nn.Conv2d(in_prev, in_prev, kernel_size=2, stride=2, bias=False)

        self.simple_fusion = nn.Sequential(
            nn.Conv2d(self.total_in, self.total_in, kernel_size=3, padding=1, bias=False),
            ChannelLayerNorm(self.total_in),
            nn.GELU()
        )

        self.vem = VerticalFeatureExtractor(in_ch=self.total_in)
        self.hem = HorizontalFeatureExtractor(in_ch=self.total_in)

        self.direction_cross_attn = DirectionCrossAttention(dim=self.total_in, num_heads=4)

        self.polar_corr = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        self.projection = nn.Sequential(
            nn.Conv2d(self.total_in * 3 + 1, self.out_ch, kernel_size=1, bias=False),
            ChannelLayerNorm(self.out_ch),
            nn.GELU()
        )

    def forward(self, g, l, f_prev, polar_feat):
        if self.downsample:
            f_prev = self.downsample_layer(f_prev)

        g_compressed = self.g_proj(g)
        l_compressed = self.l_proj(l)
        prev_compressed = self.prev_proj(f_prev)
        concat_feat = torch.cat([g_compressed, l_compressed, prev_compressed], dim=1)

        assert concat_feat.shape[1] == self.total_in, \
            f"拼接后通道数{concat_feat.shape[1]}与期望{self.total_in}不匹配！"

        simple_out = self.simple_fusion(concat_feat)

        phase_coherence = self.polar_corr(polar_feat)
        vem_out = self.vem(simple_out, phase_coherence)
        hem_out = self.hem(simple_out, phase_coherence)
        v_attended, h_attended = self.direction_cross_attn(vem_out, hem_out, phase_coherence)

        combined = torch.cat([simple_out, v_attended, h_attended, phase_coherence], dim=1)
        out = self.projection(combined)

        return out


# -----------------------------
# 其他模块
# -----------------------------
class CBAM(nn.Module):
    def __init__(self, channels, reduction_ratio=16, kernel_size=7):
        super().__init__()
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(1, channels // reduction_ratio), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(1, channels // reduction_ratio), channels, 1, bias=False),
            nn.Sigmoid()
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        ca = self.channel_attention(x)
        x = x * ca
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_input = torch.cat([avg_out, max_out], dim=1)
        sa = self.spatial_attention(spatial_input)
        x = x * sa
        return x


class MobileNetV2LocalEncoder(nn.Module):
    def __init__(self, pretrained=False, in_ch=1):
        super().__init__()
        mobilenet = models.mobilenet_v2(pretrained=pretrained)
        if in_ch != 3:
            original_conv = mobilenet.features[0][0]
            mobilenet.features[0][0] = nn.Conv2d(
                in_ch, original_conv.out_channels,
                kernel_size=original_conv.kernel_size,
                stride=original_conv.stride,
                padding=original_conv.padding,
                bias=False
            )
            if in_ch == 1 and pretrained:
                with torch.no_grad():
                    mobilenet.features[0][0].weight.data = original_conv.weight.data.mean(dim=1, keepdim=True)
        self.features = mobilenet.features
        self.channel_adjust_1_4 = nn.Sequential(nn.Conv2d(16, 64, 1, bias=False), nn.BatchNorm2d(64),
                                                nn.ReLU6(inplace=True))
        self.channel_adjust_1_8 = nn.Sequential(nn.Conv2d(24, 128, 1, bias=False), nn.BatchNorm2d(128),
                                                nn.ReLU6(inplace=True))
        self.channel_adjust_1_16 = nn.Sequential(nn.Conv2d(32, 256, 1, bias=False), nn.BatchNorm2d(256),
                                                 nn.ReLU6(inplace=True))
        self.channel_adjust_1_32 = nn.Sequential(nn.Conv2d(96, 512, 1, bias=False), nn.BatchNorm2d(512),
                                                 nn.ReLU6(inplace=True))
        self.final_adjust = nn.Sequential(nn.Conv2d(1280, 512, 1, bias=False), nn.BatchNorm2d(512),
                                          nn.ReLU6(inplace=True))
        self.cbam_1_4 = CBAM(64)
        self.cbam_1_8 = CBAM(128)
        self.cbam_1_16 = CBAM(256)
        self.cbam_1_32 = CBAM(512)
        self.size_adjust_1_4 = nn.AdaptiveAvgPool2d((128, 128))
        self.size_adjust_1_8 = nn.AdaptiveAvgPool2d((64, 64))
        self.size_adjust_1_16 = nn.AdaptiveAvgPool2d((32, 32))
        self.size_adjust_1_32 = nn.AdaptiveAvgPool2d((16, 16))

    def forward(self, x):
        features = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i == 1:
                feat_1_4 = self.channel_adjust_1_4(x)
                feat_1_4 = self.size_adjust_1_4(feat_1_4)
                feat_1_4 = self.cbam_1_4(feat_1_4)
                features.append(feat_1_4)
            elif i == 3:
                feat_1_8 = self.channel_adjust_1_8(x)
                feat_1_8 = self.size_adjust_1_8(feat_1_8)
                feat_1_8 = self.cbam_1_8(feat_1_8)
                features.append(feat_1_8)
            elif i == 6:
                feat_1_16 = self.channel_adjust_1_16(x)
                feat_1_16 = self.size_adjust_1_16(feat_1_16)
                feat_1_16 = self.cbam_1_16(feat_1_16)
                features.append(feat_1_16)
            elif i == 13:
                feat_1_32 = self.channel_adjust_1_32(x)
                feat_1_32 = self.size_adjust_1_32(feat_1_32)
                feat_1_32 = self.cbam_1_32(feat_1_32)
                features.append(feat_1_32)
        final_feat = self.final_adjust(x)
        final_feat = self.size_adjust_1_32(final_feat)
        final_feat = self.cbam_1_32(final_feat)
        return features[0], features[1], features[2], final_feat, None, None


class ResNet34Encoder(nn.Module):
    def __init__(self, pretrained=False, in_ch=1):
        super().__init__()
        resnet = models.resnet34(pretrained=pretrained)
        if in_ch != 3:
            w = resnet.conv1.weight.data
            resnet.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
            if in_ch == 1:
                resnet.conv1.weight.data = w.sum(dim=1, keepdim=True)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        feat_1_4 = self.layer1(x)
        feat_1_8 = self.layer2(feat_1_4)
        feat_1_16 = self.layer3(feat_1_8)
        feat_1_32 = self.layer4(feat_1_16)
        return feat_1_4, feat_1_8, feat_1_16, feat_1_32


class SimplifiedSS2D(nn.Module):
    def __init__(self, in_ch, hidden_dim=64):
        super().__init__()
        self.horizontal_proj = nn.Conv2d(in_ch, hidden_dim, kernel_size=1, bias=False)
        self.vertical_proj = nn.Conv2d(in_ch, hidden_dim, kernel_size=1, bias=False)
        self.output_proj = nn.Conv2d(hidden_dim * 2, in_ch, kernel_size=1, bias=False)
        self.norm = ChannelLayerNorm(in_ch)

    def forward(self, x):
        b, c, h, w = x.shape
        x_h = self.horizontal_proj(x).permute(0, 2, 1, 3).reshape(b * h, -1, w)
        x_h = F.avg_pool1d(x_h, kernel_size=3, stride=1, padding=1)
        x_h = x_h.reshape(b, h, -1, w).permute(0, 2, 1, 3)
        x_v = self.vertical_proj(x).permute(0, 3, 1, 2).reshape(b * w, -1, h)
        x_v = F.avg_pool1d(x_v, kernel_size=3, stride=1, padding=1)
        x_v = x_v.reshape(b, w, -1, h).permute(0, 2, 3, 1)
        x_ss = self.output_proj(torch.cat([x_h, x_v], dim=1))
        return self.norm(x + x_ss)


class MultiScaleDilatedConv(nn.Module):
    def __init__(self, in_ch, out_ch, dilation_rates: List[int] = [1, 3, 5, 7]):
        super().__init__()
        self.branches = nn.ModuleList()
        for rate in dilation_rates:
            self.branches.append(nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=rate, dilation=rate, bias=False),
                ChannelLayerNorm(out_ch),
                nn.GELU()
            ))
        self.fuse = nn.Conv2d(out_ch * len(dilation_rates), out_ch, kernel_size=1, bias=False)

    def forward(self, x):
        branch_outs = [branch(x) for branch in self.branches]
        return self.fuse(torch.cat(branch_outs, dim=1))


class CrossInputAttention(nn.Module):
    def __init__(self, in_ch, num_inputs=3):
        super().__init__()
        self.num_inputs = num_inputs
        self.query_proj = nn.Conv2d(in_ch, in_ch, kernel_size=1, bias=False)
        self.key_proj = nn.Conv2d(in_ch * num_inputs, num_inputs, kernel_size=1, bias=False)
        self.value_proj = nn.Conv2d(in_ch * num_inputs, in_ch * num_inputs, kernel_size=1, bias=False)
        self.output_proj = nn.Conv2d(in_ch, in_ch, kernel_size=1, bias=False)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, inputs: List[torch.Tensor]):
        concat_input = torch.cat(inputs, dim=1)
        b, _, h, w = concat_input.shape
        c = inputs[0].shape[1]
        query = self.query_proj(inputs[0])
        key = self.key_proj(concat_input)
        attn_weights = self.softmax(key)
        value = self.value_proj(concat_input).reshape(b, self.num_inputs, c, h, w)
        attn_weights = attn_weights.unsqueeze(2)
        weighted_value = (value * attn_weights).sum(dim=1)
        return self.output_proj(weighted_value)


class BiDBSSM(nn.Module):
    def __init__(self, in_ch_fuse=256, in_ch_g32=512, in_ch_l32=512, out_ch=256):
        super().__init__()
        self.proj_fuse = nn.Conv2d(in_ch_fuse, out_ch, kernel_size=1, bias=False)
        self.proj_g32 = nn.Conv2d(in_ch_g32, out_ch, kernel_size=1, bias=False)
        self.proj_l32 = nn.Conv2d(in_ch_l32, out_ch, kernel_size=1, bias=False)
        self.cross_input_attn = CrossInputAttention(out_ch, num_inputs=3)
        self.multiscale_dilated = MultiScaleDilatedConv(out_ch, out_ch)
        self.ss2d_block = SimplifiedSS2D(out_ch)
        self.eca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, max(1, out_ch // 4), kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(max(1, out_ch // 4), out_ch, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            ChannelLayerNorm(out_ch),
            nn.GELU()
        )

    def forward(self, fuse_feat, g32_feat, l32_feat):
        fuse_proj = self.proj_fuse(fuse_feat)
        g32_proj = self.proj_g32(g32_feat)
        l32_proj = self.proj_l32(l32_feat)
        inputs = [fuse_proj, g32_proj, l32_proj]
        cross_fused = self.cross_input_attn(inputs)
        local_fused = self.multiscale_dilated(cross_fused)
        long_range_fused = self.ss2d_block(local_fused)
        eca_weight = self.eca(long_range_fused)
        final_out = self.refine(long_range_fused * eca_weight)
        return final_out


class RoadAttentionDecoder(nn.Module):
    def __init__(self, num_classes=1):
        super().__init__()
        self.base_ch_1_4 = 64
        self.base_ch_1_8 = 128
        self.base_ch_1_16 = 256
        self.base_ch_1_32 = 512
        self.global_proj_1_4 = nn.Conv2d(self.base_ch_1_4, self.base_ch_1_4, 1, bias=False)
        self.local_proj_1_4 = nn.Conv2d(self.base_ch_1_4, self.base_ch_1_4, 1, bias=False)
        self.global_proj_1_8 = nn.Conv2d(self.base_ch_1_8, self.base_ch_1_8, 1, bias=False)
        self.local_proj_1_8 = nn.Conv2d(self.base_ch_1_8, self.base_ch_1_8, 1, bias=False)
        self.global_proj_1_16 = nn.Conv2d(self.base_ch_1_16, self.base_ch_1_16, 1, bias=False)
        self.local_proj_1_16 = nn.Conv2d(self.base_ch_1_16, self.base_ch_1_16, 1, bias=False)
        self.attn_1_4 = nn.Sequential(nn.Conv2d(self.base_ch_1_4, 1, 3, padding=1, bias=False), ChannelLayerNorm(1),
                                      nn.Sigmoid())
        self.attn_1_8 = nn.Sequential(nn.Conv2d(self.base_ch_1_8, 1, 3, padding=1, bias=False), ChannelLayerNorm(1),
                                      nn.Sigmoid())
        self.attn_1_16 = nn.Sequential(nn.Conv2d(self.base_ch_1_16, 1, 3, padding=1, bias=False), ChannelLayerNorm(1),
                                       nn.Sigmoid())
        self.fusion_1_4 = nn.Sequential(nn.Conv2d(self.base_ch_1_4 * 2, self.base_ch_1_4, 3, padding=1, bias=False),
                                        ChannelLayerNorm(self.base_ch_1_4), nn.GELU())
        self.fusion_1_8 = nn.Sequential(nn.Conv2d(self.base_ch_1_8 * 2, self.base_ch_1_8, 3, padding=1, bias=False),
                                        ChannelLayerNorm(self.base_ch_1_8), nn.GELU())
        self.fusion_1_16 = nn.Sequential(nn.Conv2d(self.base_ch_1_16 * 2, self.base_ch_1_16, 3, padding=1, bias=False),
                                         ChannelLayerNorm(self.base_ch_1_16), nn.GELU())
        self.up_fuse_1_16 = nn.Sequential(nn.Conv2d(256 + self.base_ch_1_16, 256, 3, padding=1, bias=False),
                                          ChannelLayerNorm(256), nn.GELU(),
                                          nn.Conv2d(256, 128, 3, padding=1, bias=False), ChannelLayerNorm(128),
                                          nn.GELU())
        self.up_fuse_1_8 = nn.Sequential(nn.Conv2d(128 + self.base_ch_1_8, 128, 3, padding=1, bias=False),
                                         ChannelLayerNorm(128), nn.GELU(), nn.Conv2d(128, 64, 3, padding=1, bias=False),
                                         ChannelLayerNorm(64), nn.GELU())
        self.up_fuse_1_4 = nn.Sequential(nn.Conv2d(64 + self.base_ch_1_4, 64, 3, padding=1, bias=False),
                                         ChannelLayerNorm(64), nn.GELU(), nn.Conv2d(64, 32, 3, padding=1, bias=False),
                                         ChannelLayerNorm(32), nn.GELU())
        self.head = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1, bias=False), ChannelLayerNorm(16), nn.GELU(),
                                  nn.Conv2d(16, num_classes, 1))

    def forward(self, global_feats, local_feats):
        g1_4, g1_8, g1_16, g1_32 = global_feats
        l1_4, l1_8, l1_16, l1_32 = local_feats
        g1_4_proj = self.global_proj_1_4(g1_4)
        l1_4_proj = self.local_proj_1_4(l1_4)
        g1_4_attn = g1_4_proj * self.attn_1_4(g1_4_proj)
        l1_4_attn = l1_4_proj * self.attn_1_4(l1_4_proj)
        fused_1_4 = self.fusion_1_4(torch.cat([g1_4_attn, l1_4_attn], dim=1))
        g1_8_proj = self.global_proj_1_8(g1_8)
        l1_8_proj = self.local_proj_1_8(l1_8)
        g1_8_attn = g1_8_proj * self.attn_1_8(g1_8_proj)
        l1_8_attn = l1_8_proj * self.attn_1_8(l1_8_proj)
        fused_1_8 = self.fusion_1_8(torch.cat([g1_8_attn, l1_8_attn], dim=1))
        g1_16_proj = self.global_proj_1_16(g1_16)
        l1_16_proj = self.local_proj_1_16(l1_16)
        g1_16_attn = g1_16_proj * self.attn_1_16(g1_16_proj)
        l1_16_attn = l1_16_proj * self.attn_1_16(l1_16_proj)
        fused_1_16 = self.fusion_1_16(torch.cat([g1_16_attn, l1_16_attn], dim=1))
        up_1_16 = F.interpolate(g1_32, size=fused_1_16.shape[-2:], mode='bilinear', align_corners=False)
        fuse_1_16 = self.up_fuse_1_16(torch.cat([up_1_16, fused_1_16], dim=1))
        up_1_8 = F.interpolate(fuse_1_16, size=fused_1_8.shape[-2:], mode='bilinear', align_corners=False)
        fuse_1_8 = self.up_fuse_1_8(torch.cat([up_1_8, fused_1_8], dim=1))
        up_1_4 = F.interpolate(fuse_1_8, size=fused_1_4.shape[-2:], mode='bilinear', align_corners=False)
        fuse_1_4 = self.up_fuse_1_4(torch.cat([up_1_4, fused_1_4], dim=1))
        logits = self.head(fuse_1_4)
        target_size = (fused_1_4.shape[-2] * 4, fused_1_4.shape[-1] * 4)
        logits = F.interpolate(logits, size=target_size, mode='bilinear', align_corners=False)
        return logits


# -----------------------------
# 双分支网络（DualBranchNet）
# -----------------------------
class DualBranchNet(nn.Module):
    def __init__(self, num_classes=1, pretrained=False, img_size=512):
        super().__init__()
        self.global_encoder = ResNet34Encoder(pretrained=pretrained, in_ch=1)
        self.local_encoder = MobileNetV2LocalEncoder(pretrained=False, in_ch=1)
        self.global_input_conv = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.polar_feature_processor = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, padding=1, bias=False),
            ChannelLayerNorm(16),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            ChannelLayerNorm(32),
            nn.GELU()
        )

        self.fuse4 = FusionBlock(in_g=64, in_l=64, in_prev=64, out_ch=64, downsample=False)
        self.fuse8 = FusionBlock(in_g=128, in_l=128, in_prev=64, out_ch=128, downsample=True)
        self.fuse16 = FusionBlock(in_g=256, in_l=256, in_prev=128, out_ch=256, downsample=True)
        self.fuse32 = FusionBlock(in_g=512, in_l=512, in_prev=256, out_ch=256, downsample=True)

        self.bi_dbssm = BiDBSSM(in_ch_fuse=256, in_ch_g32=512, in_ch_l32=512, out_ch=256)
        self.f16_downsample = nn.AvgPool2d(kernel_size=2, stride=2)
        self.decoder = RoadAttentionDecoder(num_classes=num_classes)
        self.img_size = img_size

    def complex_avg_pool(self, complex_tensor, avg_pool):
        """
        复数张量池化：拆分实部+虚部→分别池化→重组复数
        Args:
            complex_tensor: 复数张量，shape=(b, 1, H, W)
            avg_pool: 已初始化的AvgPool2d（5×5窗口）
        Returns:
            pooled_complex: 池化后的复数张量，shape同上
        """
        real_part = complex_tensor.real  # 拆分实部（实数）
        imag_part = complex_tensor.imag  # 拆分虚部（实数）
        pooled_real = avg_pool(real_part)  # 实数池化
        pooled_imag = avg_pool(imag_part)  # 实数池化
        return torch.complex(pooled_real, pooled_imag)  # 重组复数


    def _compute_multiscale_polar_feats(self, hh_complex, vv_complex):
        b, _, H, W = hh_complex.shape

        hh_real = hh_complex[:, 0:1, :, :]  # (b, 1, H, W)：HH实部
        hh_imag = hh_complex[:, 1:2, :, :]  # (b, 1, H, W)：HH虚部
        vv_real = vv_complex[:, 0:1, :, :]  # (b, 1, H, W)：VV实部
        vv_imag = vv_complex[:, 1:2, :, :]  # (b, 1, H, W)：VV虚部

        hh_full = torch.complex(hh_real, hh_imag)  # (b, 1, H, W)
        vv_full = torch.complex(vv_real, vv_imag)  # (b, 1, H, W)

        avg_pool_5x5 = nn.AvgPool2d(
            kernel_size=5,
            stride=1,
            padding=2,
            count_include_pad=False
        )

        hh_vv_conj = hh_full * torch.conj(vv_full)
        E_hhvv = self.complex_avg_pool(hh_vv_conj, avg_pool_5x5)
        E_hh = self.complex_avg_pool(hh_full, avg_pool_5x5)
        E_vv = self.complex_avg_pool(vv_full, avg_pool_5x5)
        cov_hhvv = E_hhvv - E_hh * torch.conj(E_vv)

        hh_mag_sq = torch.abs(hh_full) ** 2
        E_hh2 = avg_pool_5x5(hh_mag_sq)
        var_hh = E_hh2 - torch.abs(E_hh) ** 2

        vv_mag_sq = torch.abs(vv_full) ** 2
        E_vv2 = avg_pool_5x5(vv_mag_sq)
        var_vv = E_vv2 - torch.abs(E_vv) ** 2

        denominator = torch.sqrt(torch.clamp(var_hh * var_vv, min=1e-8))
        coherence = torch.abs(cov_hhvv) / denominator
        coherence = (coherence - coherence.min()) / (coherence.max() - coherence.min() + 1e-8)

        hh_mag = torch.sqrt(hh_real ** 2 + hh_imag ** 2)
        vv_mag = torch.sqrt(vv_real ** 2 + vv_imag ** 2)
        mag_sum = hh_mag + vv_mag
        mag_diff = torch.abs(hh_mag - vv_mag)
        mag_mul = hh_mag * vv_mag

        polar_base = torch.cat([mag_sum, mag_diff, mag_mul, coherence], dim=1)

        polar_feat = self.polar_feature_processor(polar_base)

        scales = [1 / 4, 1 / 8, 1 / 16, 1 / 32]
        multi_scale_feats = []
        for scale in scales:
            target_H = int(H * scale)
            target_W = int(W * scale)
            feat = F.interpolate(
                polar_feat,
                size=(target_H, target_W),
                mode='bilinear',
                align_corners=False
            )
            multi_scale_feats.append(feat)

        return multi_scale_feats

    def forward(self, global_in, local_in, hh_complex, vv_complex):
        g1_4, g1_8, g1_16, g1_32 = self.global_encoder(global_in)
        l1_4, l1_8, l1_16, l1_32, _, _ = self.local_encoder(local_in)

        polar_feats = self._compute_multiscale_polar_feats(hh_complex, vv_complex)
        polar_1_4, polar_1_8, polar_1_16, polar_1_32 = polar_feats

        g0 = self.global_input_conv(global_in)
        g0_pool = F.max_pool2d(g0, kernel_size=4, stride=4)

        F_4 = self.fuse4(g1_4, l1_4, g0_pool, polar_1_4)
        F_8 = self.fuse8(g1_8, l1_8, F_4, polar_1_8)
        F_16 = self.fuse16(g1_16, l1_16, F_8, polar_1_16)
        F_32 = self.fuse32(g1_32, l1_32, F_16, polar_1_32)

        F_16_down = self.f16_downsample(F_16)
        bi_out = self.bi_dbssm(F_16_down, g1_32, l1_32)
        global_feats = (g1_4, g1_8, g1_16, bi_out)
        local_feats = (l1_4, l1_8, l1_16, l1_32)
        logits = self.decoder(global_feats, local_feats)

        return logits


# -----------------------------
# 损失函数
# -----------------------------
class FocalLossWrapper(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, adaptive_alpha=False):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.adaptive_alpha = adaptive_alpha

    def forward(self, logits, targets):
        if logits.dim() == 4 and logits.shape[1] == 1:
            logits = logits.squeeze(1)
        targets = targets.float().to(logits.device)
        if targets.dim() == 4 and targets.shape[1] == 1:
            targets = targets.squeeze(1)

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')

        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        focal_factor = (1 - p_t) ** self.gamma

        if self.adaptive_alpha:
            pos_ratio = targets.mean().item()
            alpha_t = pos_ratio * targets + (1 - pos_ratio) * (1 - targets)
        else:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets) if self.alpha is not None else 1.0

        loss = alpha_t * focal_factor * bce
        return loss.mean()


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        if logits.dim() == 4 and logits.shape[1] == 1:
            logits = logits.squeeze(1)
        probs = torch.sigmoid(logits)
        targets = targets.float().to(probs.device)
        if targets.dim() == 4 and targets.shape[1] == 1:
            targets = targets.squeeze(1)

        intersection = (probs * targets).sum()
        union = probs.sum() + targets.sum()
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice

class CombinedLoss(nn.Module):
    def __init__(self, focal_alpha=0.75, focal_gamma=2.0, dice_lambda=0.5):
        super().__init__()
        self.focal = FocalLossWrapper(alpha=focal_alpha, gamma=focal_gamma, adaptive_alpha=True)
        self.dice = DiceLoss()
        self.lambda_ = dice_lambda

    def forward(self, logits, targets):
        focal_loss = self.focal(logits, targets)
        dice_loss = self.dice(logits, targets)
        return focal_loss + self.lambda_ * dice_loss


# -----------------------------
# 测试/训练代码
# -----------------------------
if __name__ == '__main__':
    import torch.optim as optim

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        raise RuntimeError("需GPU运行")

    model = DualBranchNet(pretrained=False, num_classes=1, img_size=512).to(device)
    loss_fn = CombinedLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scaler = torch.cuda.amp.GradScaler()

    batch_size = 1
    global_in = torch.randn(batch_size, 1, 512, 512).to(device)
    local_in = torch.randn(batch_size, 1, 512, 512).to(device)
    hh_complex = torch.randn(batch_size, 2, 512, 512).to(device)
    vv_complex = torch.randn(batch_size, 2, 512, 512).to(device)
    targets = torch.randint(0, 2, size=(batch_size, 1, 512, 512)).float().to(device)

    model.train()
    optimizer.zero_grad()
    with torch.cuda.amp.autocast():
        output = model(global_in, local_in, hh_complex, vv_complex)
        loss = loss_fn(output, targets)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    assert output.shape == (batch_size, 1, 512, 512), "输出尺寸不匹配"
    print(f"✅ 模型修改成功！前向传播正常，损失值：{loss.item():.4f}")
