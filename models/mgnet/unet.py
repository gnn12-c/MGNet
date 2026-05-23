import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.blocks import UnetOutBlock, UnetResBlock
from .blocks import Upsample, get_mkformer, get_geformer, Downsample, \
    MultiKernelGroupConv3d, CatFusion


def get_unet_acdc(in_channels, num_classes):
    channels = [32, 64, 128, 256, 320]
    kernels = [[1, 3, 3], [1, 3, 3], [[1, 1, 1], [3, 3, 3], [1, 5, 5]], [[1, 1, 1], [3, 3, 3], [1, 5, 5]], [[1, 1, 1], [3, 3, 3], [1, 5, 5]]]
    strides = [[1, 2, 2], [2, 2, 2], [2, 2, 2], [1, 2, 2]]
    depths = [2, 2, 6, 2]
    dropout = [0.] * 8
    drop_path = [0.1] * 8
    layer_scale_init_value = [None] * 8
    res_scale_init_value = [None, None, None, 1,0, 1,0, None, None, 1.0]
    return UNet(
        channels,
        kernels,
        strides,
        in_channels,
        num_classes,
        depths,
        dropout,
        drop_path,
        layer_scale_init_value,
        res_scale_init_value,
    )

def get_unet_brats2020(in_channels, num_classes):
    channels = [32, 64, 128, 256, 320]
    kernels = [[3, 3, 3], [3, 3, 3], [[1, 1, 1], [3, 3, 3], [1, 5, 5]], [[1, 1, 1], [3, 3, 3], [5, 5, 5]], [[1, 1, 1], [3, 3, 3], [5, 5, 5]]]
    strides = [[1, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]]
    depths = [2, 2, 6, 2]
    dropout = [0.] * 8
    drop_path = [0.1] * 8
    layer_scale_init_value = [None] * 8
    res_scale_init_value = [None, None, None, 1,0, 1,0, None, None, 1.0]
    return UNet(
        channels,
        kernels,
        strides,
        in_channels,
        num_classes,
        depths,
        dropout,
        drop_path,
        layer_scale_init_value,
        res_scale_init_value,
    )


class UNet(nn.Module):
    def __init__(
            self,
            channels,
            kernels,
            strides,
            input_channels,
            num_classes,
            depths,
            dropout=None,
            drop_path=None,
            layer_scale_init_value=None,
            res_scale_init_value=None,
            deep_supervision=False,
    ):
        super().__init__()
        self.channels = channels
        self.kernels = kernels[1:]
        self.strides = strides
        self.depths = depths
        self.dropout = dropout
        self.drop_path = drop_path
        self.layer_scale_init_value = layer_scale_init_value
        self.res_scale_init_value = res_scale_init_value

        self.encoder_blocks, self.downsamples = self.get_encoder_blocks()
        self.bottleneck = self.get_bottleneck()
        self.decoder_blocks, self.upsamples, self.cats = self.get_decoder_blocks()

        self.input_block = UnetResBlock(3, input_channels, channels[0], kernels[0], 1, ("INSTANCE", {"affine": True}))
        self.output_block = UnetOutBlock(3, channels[0], num_classes)

        # print(len(self.encoder_blocks))
        # print(len(self.downsamples))
        # print(len(self.upsamples))
        # print(len(self.cats))
        # print(len(self.decoder_blocks))


    def get_encoder_blocks(self):
        in_channels = self.channels[:-1]
        out_channels = self.channels[1:]
        kernels = self.kernels
        strides = self.strides
        dropouts = self.dropout[:len(self.dropout) // 2]
        drop_paths = self.drop_path[:len(self.drop_path) // 2]
        layer_scale_init_value = self.layer_scale_init_value[:len(self.layer_scale_init_value) // 2]
        res_scale_init_value = self.res_scale_init_value[:len(self.res_scale_init_value) // 2]

        encoder_blocks = nn.ModuleList()
        downsamples = nn.ModuleList()
        for idx, (i, o, k, s, d, do, dp, ls, rs) in enumerate(zip(
                in_channels, out_channels, kernels, strides, self.depths, dropouts, drop_paths,
                layer_scale_init_value, res_scale_init_value
        )):
            block = []
            if idx == 0:
                for jdx in range(0, d):
                    print(k)
                    block.append(
                        UnetResBlock(3, i, i, k, 1, ("INSTANCE", {"affine": True}))
                    )
                    # block.append(get_mkformer(i, k, i, do, dp, ls, rs))
                    # block.append(get_geformer(i, i // 32, do, dp, ls, rs))
                    # block.append(get_gmformer(i, 8, 3, do, dp, ls, rs))
            elif idx in [1, 2, 3]:
                for jdx in range(0, d):
                    block.append(get_mkformer(i, k, i, do, dp, ls, rs))
            # elif idx == 3:
            #     for jdx in range(d):
            #         block.append(get_geformer(i, i // 32, do, dp, ls, rs))
            else:
                raise IndexError("haha sb")
            block = nn.Sequential(*block)
            encoder_blocks.append(block)
            downsamples.append(Downsample(i, o, s))

        return encoder_blocks, downsamples

    def get_bottleneck(self):
        return nn.Sequential(
            get_geformer(
                self.channels[-1],
                self.channels[-1] // 32,
                0.1,
                0.1,
                0,
                1.0,
            ),
            get_geformer(
                self.channels[-1],
                self.channels[-1] // 32,
                0.1,
                0.1,
                0,
                1.0,
            ),
            get_geformer(
                self.channels[-1],
                self.channels[-1] // 32,
                0.1,
                0.1,
                0,
                1.0,
            ),
        )

    def get_decoder_blocks(self):
        channels = self.channels[::-1]
        in_channels = channels[:-1]
        out_channels = channels[1:]
        kernels = self.kernels[::-1]
        strides = self.strides[::-1]
        dropouts = self.dropout[len(self.dropout) // 2:]
        drop_paths = self.drop_path[len(self.drop_path) // 2:]
        layer_scale_init_value = self.layer_scale_init_value[len(self.layer_scale_init_value) // 2:]
        res_scale_init_value = self.res_scale_init_value[len(self.res_scale_init_value) // 2:]

        decoder_blocks = nn.ModuleList()
        upsamples = nn.ModuleList()
        cats = nn.ModuleList()
        for idx, (i, o, k, s, do, dp, ls, rs) in enumerate(zip(
                in_channels, out_channels, kernels, strides, dropouts, drop_paths,
                layer_scale_init_value, res_scale_init_value
        )):
            upsamples.append(Upsample(i, o, s))
            cats.append(CatFusion(o, k[1]))

            if idx in [0, 1, 2]:
                decoder_blocks.append(
                    nn.Sequential(
                        get_mkformer(o, k, o, do, dp, ls, rs),
                        get_mkformer(o, k, o, do, dp, ls, rs),
                    )
                )
            elif idx == 3:
                decoder_blocks.append(
                    UnetResBlock(3, o, o, k, 1, ("INSTANCE", {"affine": True}))
                    # nn.Sequential(
                    #     get_mkformer(o, k, o, do, dp, ls, rs),
                    #     get_mkformer(o, k, o, do, dp, ls, rs),
                    # )
                )
            else:
                raise IndexError("haha sb")
        return decoder_blocks, upsamples, cats


    def forward(self, x):
        x = self.input_block(x)
        skips = []
        for idx, stage in enumerate(self.encoder_blocks):
            x = stage(x)
            skips.append(x)
            x = self.downsamples[idx](x)

        x = self.bottleneck(x)
        skips = skips[::-1]

        for idx, (stage, up, fusion) in enumerate(zip(self.decoder_blocks, self.upsamples, self.cats)):
            x = up(x)
            x = fusion(x, skips[idx])
            x = stage(x)

        x = self.output_block(x)

        return x

    def forward_with_profiling(self, x):
        timing_records = []

        def start_timer():
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event

        def end_timer(start_event, stage_name):
            end_event = torch.cuda.Event(enable_timing=True)
            end_event.record()
            timing_records.append((stage_name, start_event, end_event))

        # Input Block
        start = start_timer()
        x = self.input_block(x)
        end_timer(start, "Input Block")

        # Encoder Loop
        skips = []
        for idx, stage in enumerate(self.encoder_blocks):
            start = start_timer()
            x = stage(x)
            end_timer(start, f"Encoder Stage {idx}")
            print(x.shape)
            skips.append(x)

            start = start_timer()
            x = self.downsamples[idx](x)
            end_timer(start, f"Downsamples {idx}")

        start = start_timer()
        x = self.bottleneck(x)
        end_timer(start, "Bottleneck")

        skips = skips[::-1]

        for idx, (stage, up, fusion) in enumerate(zip(self.decoder_blocks, self.upsamples, self.cats)):
            start = start_timer()
            x = up(x)
            end_timer(start, f"Upsamples {idx}")

            print(x.shape, skips[idx].shape)
            start = start_timer()
            x = fusion(x, skips[idx])
            end_timer(start, f"Fusion {idx}")

            start = start_timer()
            x = stage(x)
            end_timer(start, f"Decoder Stage {idx}")

        start = start_timer()
        x = self.output_block(x)
        end_timer(start, "Output Block")

        torch.cuda.synchronize()

        print("\n" + "=" * 40)
        print(f"{'Stage Name':<25} | {'Time (ms)':>10}")
        print("-" * 40)

        total_time = 0
        for name, s, e in timing_records:
            elapsed = s.elapsed_time(e)
            total_time += elapsed
            print(f"{name:<25} | {elapsed:10.2f} ms")

        print("-" * 40)
        print(f"{'Total Forward Time':<25} | {total_time:10.2f} ms")
        print("=" * 40 + "\n")

        return x

    def switch_2_deploy(self):
        for name, module in self.named_modules():
            if isinstance(module, MultiKernelGroupConv3d):
                module.switch_to_deploy()

if __name__ == "__main__":
    import torch
    from fvcore.nn import FlopCountAnalysis, flop_count_table

    # 打印各层详细表格

    def print_model_parameters(model: nn.Module):
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print("--- 模型参数统计 ---")
        print(f"总参数量 (Total Parameters): {total_params:,}")
        print(f"可训练参数量 (Trainable Parameters): {trainable_params:,}")
        print(f"总参数量 (M): {total_params / 1_000_000:.2f}M")
        print(f"可训练参数量 (M): {trainable_params / 1_000_000:.2f}M")
        print("--------------------")

    device = torch.device("cuda")
    model = get_unet_acdc(1, 4).to(device)
    print_model_parameters(model)


    input_tensor = torch.randn(1, 1, 32, 256, 256).to(device)

    # 计算 FLOPs
    flops = FlopCountAnalysis(model, input_tensor)
    print(f"总计算量: {flops.total() / 1e9:.2f} GFLOPS")
    print(flop_count_table(flops))
# if __name__ == "__main__":
#     def print_model_parameters(model: nn.Module):
#         total_params = sum(p.numel() for p in model.parameters())
#         trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
#         print("--- 模型参数统计 ---")
#         print(f"总参数量 (Total Parameters): {total_params:,}")
#         print(f"可训练参数量 (Trainable Parameters): {trainable_params:,}")
#         print(f"总参数量 (M): {total_params / 1_000_000:.2f}M")
#         print(f"可训练参数量 (M): {trainable_params / 1_000_000:.2f}M")
#         print("--------------------")
#
#     device = torch.device("cuda")
#     model = get_unet_acdc(1, 4).to(device)


    # print_model_parameters(model)
    # input_tensor = torch.randn(1, 1, 20, 192, 192).to(device)
    # output = model(input_tensor)
    # print(output.shape)

    # model.train()
    # with torch.no_grad():
    #     for _ in range(5):
    #         _ = model(input_tensor)
    # print("Tr")
    # with torch.no_grad():
    #     outputs = model.forward_with_profiling(input_tensor)
    # print(f"Output shape: {outputs.shape}")

    # model.eval()
    # with torch.no_grad():
    #     for _ in range(5):
    #         _ = model(input_tensor)
    # print("Val")
    # with torch.no_grad():
    #     outputs = model.forward_with_profiling(input_tensor)
    # print(f"Output shape: {outputs.shape}")

    # model.switch_2_deploy()
    # model.eval()
    # with torch.no_grad():
    #     for _ in range(5):
    #         _ = model(input_tensor)
    # print("Dep")
    # with torch.no_grad():
    #     outputs = model.forward_with_profiling(input_tensor)
    # print(f"Output shape: {outputs.shape}")

    # print_model_parameters(model)

