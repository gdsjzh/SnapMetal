#include "snapmetal/runtime.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

using namespace snapmetal;

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_us(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

std::shared_ptr<runtime::SnapRenderPipeline> make_bench_rpipe(runtime::SnapDevice& dev,
                                                              uint32_t tex_slots,
                                                              uint32_t samp_slots,
                                                              bool with_inline_sampler) {
    auto rpipe = std::make_shared<runtime::SnapRenderPipeline>();
    rpipe->pipe_id = 1u;
    rpipe->vs.stage = compiler::ShaderStage::Vertex;
    rpipe->vs.code = {0ull, 0ull};
    rpipe->vs.instrlen = 1u;
    rpipe->vs.full_reg_footprint = 2u;
    rpipe->fs.stage = compiler::ShaderStage::Fragment;
    rpipe->fs.code = {0ull, 0ull};
    rpipe->fs.instrlen = 1u;
    rpipe->fs.full_reg_footprint = 2u;
    for (uint32_t i = 0u; i < tex_slots; ++i) {
        compiler::TextureBindingInfo tb{};
        tb.metal_index = i;
        tb.hw_slot = i;
        rpipe->fs.texture_bindings.push_back(tb);
    }
    for (uint32_t i = 0u; i < samp_slots; ++i) {
        compiler::SamplerBindingInfo sb{};
        sb.metal_index = i;
        sb.hw_slot = i;
        sb.is_inline = with_inline_sampler && (i == samp_slots - 1u);
        sb.inline_bits = 0x111u;
        rpipe->fs.sampler_bindings.push_back(sb);
    }
    rpipe->fs.rebuild_inline_sampler_cache();
    rpipe->vs_bo = dev.alloc_gpu_bo(4096u);
    rpipe->fs_bo = dev.alloc_gpu_bo(4096u);
    rpipe->color_target_count = 1u;
    rpipe->color_formats[0] = 80u;
    rpipe->hw_desc.vertex_shader = &rpipe->vs;
    rpipe->hw_desc.fragment_shader = &rpipe->fs;
    rpipe->hw_desc.vs_gpu_va = rpipe->vs_bo->gpu_va;
    rpipe->hw_desc.fs_gpu_va = rpipe->fs_bo->gpu_va;
    rpipe->hw_desc.color_target_count = 1u;
    rpipe->hw_desc.color_formats[0] = gmem::PixelFormat::BGRA8Unorm;
    return rpipe;
}

std::shared_ptr<runtime::SnapComputePipeline> make_bench_cpipe(runtime::SnapDevice& dev) {
    auto cpipe = std::make_shared<runtime::SnapComputePipeline>();
    cpipe->pipe_id = 2u;
    cpipe->cs.stage = compiler::ShaderStage::Compute;
    cpipe->cs.code = {0ull, 0ull};
    cpipe->cs.instrlen = 1u;
    cpipe->cs.full_reg_footprint = 2u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        compiler::BufferBindingInfo bb{};
        bb.metal_index = i;
        bb.const_slot = i;
        cpipe->cs.buffer_bindings.push_back(bb);
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        compiler::TextureBindingInfo tb{};
        tb.metal_index = i;
        tb.hw_slot = i;
        cpipe->cs.texture_bindings.push_back(tb);
    }
    cpipe->cs_bo = dev.alloc_gpu_bo(4096u);
    return cpipe;
}

void bench_render_draw_steady(runtime::SnapDevice& dev,
                              const std::shared_ptr<runtime::SnapRenderPipeline>& rpipe,
                              const std::shared_ptr<runtime::SnapTexture>& rt,
                              const std::vector<std::shared_ptr<runtime::SnapBuffer>>& bufs,
                              const std::vector<std::shared_ptr<runtime::SnapTexture>>& texs,
                              const std::shared_ptr<runtime::SnapSampler>& samp,
                              int iters) {
    auto q = dev.new_command_queue();
    // Warmup
    for (int w = 0; w < 5; ++w) {
        auto cb = q->create_command_buffer();
        for (int p = 0; p < 10; ++p) {
            runtime::RenderPassBeginDesc rp{};
            rp.width = 64u;
            rp.height = 64u;
            rp.colors[0].texture = rt;
            cb->begin_render_pass(rp);
            cb->render_set_pipeline(rpipe);
            for (int d = 0; d < 20; ++d) {
                cb->render_set_vertex_buffer(0u, bufs[d & 3], 0u);
                cb->render_set_fragment_buffer(0u, bufs[d & 3], 0u);
                cb->render_set_fragment_texture(0u, texs[d & 7]);
                cb->render_set_fragment_sampler(0u, samp);
                cb->render_draw(a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            }
            cb->end_render_pass();
        }
        cb->commit();
        cb->wait_until_completed();
    }

    const auto t0 = Clock::now();
    for (int it = 0; it < iters; ++it) {
        auto cb = q->create_command_buffer();
        for (int p = 0; p < 10; ++p) {
            runtime::RenderPassBeginDesc rp{};
            rp.width = 64u;
            rp.height = 64u;
            rp.colors[0].texture = rt;
            cb->begin_render_pass(rp);
            cb->render_set_pipeline(rpipe);
            for (int d = 0; d < 20; ++d) {
                // Intentionally rebind same slots frequently like Metal apps do.
                cb->render_set_vertex_buffer(0u, bufs[d & 3], 0u);
                cb->render_set_fragment_buffer(0u, bufs[d & 3], 0u);
                cb->render_set_fragment_texture(0u, texs[d & 7]);
                cb->render_set_fragment_sampler(0u, samp);
                cb->render_draw(a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            }
            cb->end_render_pass();
        }
        cb->commit();
        cb->wait_until_completed();
    }
    const auto t1 = Clock::now();
    std::printf("render_draw_steady:      %8.2f us/iter (%d iters, 10x20 draws)\n",
                elapsed_us(t0, t1) / iters, iters);
}

void bench_render_draw_churn(runtime::SnapDevice& dev,
                             const std::shared_ptr<runtime::SnapRenderPipeline>& rpipe,
                             const std::shared_ptr<runtime::SnapTexture>& rt,
                             const std::vector<std::shared_ptr<runtime::SnapBuffer>>& bufs,
                             const std::vector<std::shared_ptr<runtime::SnapTexture>>& texs,
                             const std::shared_ptr<runtime::SnapSampler>& samp,
                             int iters) {
    auto q = dev.new_command_queue();
    const size_t n_buf = bufs.size();
    const size_t n_tex = texs.size();
    // Warmup
    for (int w = 0; w < 3; ++w) {
        auto cb = q->create_command_buffer();
        size_t idx = 0u;
        for (int p = 0; p < 28; ++p) {
            runtime::RenderPassBeginDesc rp{};
            rp.width = 64u;
            rp.height = 64u;
            rp.colors[0].texture = rt;
            cb->begin_render_pass(rp);
            cb->render_set_pipeline(rpipe);
            for (int d = 0; d < 5; ++d) {
                cb->render_set_vertex_buffer(0u, bufs[idx % n_buf], 0u);
                cb->render_set_fragment_buffer(0u, bufs[(idx + 1u) % n_buf], 0u);
                cb->render_set_fragment_texture(0u, texs[idx % n_tex]);
                cb->render_set_fragment_texture(1u, texs[(idx + 1u) % n_tex]);
                cb->render_set_fragment_texture(2u, texs[(idx + 2u) % n_tex]);
                cb->render_set_fragment_texture(3u, texs[(idx + 3u) % n_tex]);
                cb->render_set_fragment_sampler(0u, samp);
                cb->render_draw(a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
                ++idx;
            }
            cb->end_render_pass();
        }
        cb->commit();
        cb->wait_until_completed();
    }

    const auto t0 = Clock::now();
    for (int it = 0; it < iters; ++it) {
        auto cb = q->create_command_buffer();
        size_t idx = 0u;
        for (int p = 0; p < 28; ++p) {
            runtime::RenderPassBeginDesc rp{};
            rp.width = 64u;
            rp.height = 64u;
            rp.colors[0].texture = rt;
            cb->begin_render_pass(rp);
            cb->render_set_pipeline(rpipe);
            for (int d = 0; d < 5; ++d) {
                cb->render_set_vertex_buffer(0u, bufs[idx % n_buf], 0u);
                cb->render_set_fragment_buffer(0u, bufs[(idx + 1u) % n_buf], 0u);
                cb->render_set_fragment_texture(0u, texs[idx % n_tex]);
                cb->render_set_fragment_texture(1u, texs[(idx + 1u) % n_tex]);
                cb->render_set_fragment_texture(2u, texs[(idx + 2u) % n_tex]);
                cb->render_set_fragment_texture(3u, texs[(idx + 3u) % n_tex]);
                cb->render_set_fragment_sampler(0u, samp);
                cb->render_draw(a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
                ++idx;
            }
            cb->end_render_pass();
        }
        cb->commit();
        cb->wait_until_completed();
    }
    const auto t1 = Clock::now();
    std::printf("render_draw_churn:       %8.2f us/iter (%d iters, 28x5 draws, 256 BOs)\n",
                elapsed_us(t0, t1) / iters, iters);
}

void bench_compute_dispatch(runtime::SnapDevice& dev,
                            const std::shared_ptr<runtime::SnapComputePipeline>& cpipe,
                            const std::vector<std::shared_ptr<runtime::SnapBuffer>>& bufs,
                            const std::vector<std::shared_ptr<runtime::SnapTexture>>& texs,
                            int iters) {
    auto q = dev.new_command_queue();
    for (int w = 0; w < 5; ++w) {
        auto cb = q->create_command_buffer();
        cb->begin_compute_pass();
        cb->compute_set_pipeline(cpipe);
        for (int d = 0; d < 20; ++d) {
            cb->compute_set_buffer(0u, bufs[d & 7], 0u);
            cb->compute_set_texture(0u, texs[d & 7]);
            cb->compute_dispatch(4u, 4u, 1u, 8u, 8u, 1u);
        }
        cb->end_compute_pass();
        cb->commit();
        cb->wait_until_completed();
    }
    const auto t0 = Clock::now();
    for (int it = 0; it < iters; ++it) {
        auto cb = q->create_command_buffer();
        cb->begin_compute_pass();
        cb->compute_set_pipeline(cpipe);
        for (int d = 0; d < 20; ++d) {
            cb->compute_set_buffer(0u, bufs[d & 7], 0u);
            cb->compute_set_texture(0u, texs[d & 7]);
            cb->compute_dispatch(4u, 4u, 1u, 8u, 8u, 1u);
        }
        cb->end_compute_pass();
        cb->commit();
        cb->wait_until_completed();
    }
    const auto t1 = Clock::now();
    std::printf("compute_dispatch:        %8.2f us/iter (%d iters, 20 dispatches)\n",
                elapsed_us(t0, t1) / iters, iters);
}

void bench_flush_tracked(runtime::SnapDevice& dev,
                         const std::vector<std::shared_ptr<runtime::SnapBuffer>>& bufs,
                         int iters) {
    auto q = dev.new_command_queue();
    // Warmup + force 8+ extra_stage_bos_ by staging large blobs (> 64 KiB each).
    std::vector<uint8_t> blob(64u * 1024u, 0x33u);
    auto run_once = [&]() {
        auto cb = q->create_command_buffer();
        cb->begin_blit_pass();
        for (size_t i = 0u; i < 8u; ++i) {
            // Allocate multiple stage BOs inside CB via render_set_fragment_bytes overflow or copy
            cb->blit_fill_buffer(bufs[i], 0u, 16u, 0u);
        }
        cb->end_blit_pass();
        // Track all 256 unique BOs + trigger 8 extra_stage_bos_ via stage_bytes in compute pass.
        cb->begin_compute_pass();
        for (size_t i = 0u; i < 8u; ++i) {
            cb->compute_set_bytes(0u, blob.data(), blob.size());
        }
        for (size_t i = 0u; i < bufs.size(); ++i) {
            cb->compute_set_buffer(static_cast<uint32_t>(i & 31u), bufs[i], 0u);
        }
        cb->end_compute_pass();
        cb->commit();
        cb->wait_until_completed();
    };
    for (int w = 0; w < 5; ++w) run_once();
    const auto t0 = Clock::now();
    for (int it = 0; it < iters; ++it) run_once();
    const auto t1 = Clock::now();
    std::printf("flush_tracked_for_gpu:   %8.2f us/iter (%d iters, 256 BOs + 8 extra_stage)\n",
                elapsed_us(t0, t1) / iters, iters);
}

void bench_small_handle_set(int iters) {
    runtime::SmallHandleSet set;
    volatile uint64_t sink = 0u;
    const auto t0 = Clock::now();
    for (int it = 0; it < iters; ++it) {
        set.clear();
        for (uint64_t i = 1u; i <= 256u; ++i) {
            if (set.insert(i * 1315423911ull)) sink += i;
        }
        for (uint64_t i = 1u; i <= 256u; ++i) {
            if (set.count(i * 1315423911ull)) sink += 1u;
        }
        for (uint64_t i = 1u; i <= 256u; i += 2u) {
            set.erase(i * 1315423911ull);
        }
    }
    const auto t1 = Clock::now();
    (void)sink;
    std::printf("small_handle_set_256:    %8.2f us/iter (%d iters)\n",
                elapsed_us(t0, t1) / iters, iters);
}

} // namespace

int main() {
    auto dev = runtime::SnapDevice::open_mock();
    if (!dev || !dev->valid()) {
        std::fprintf(stderr, "open_mock failed\n");
        return 1;
    }

    runtime::TextureDescriptor rt_desc{};
    rt_desc.pixel_format = 80u;
    rt_desc.width = 64u;
    rt_desc.height = 64u;
    rt_desc.depth = 1u;
    rt_desc.mip_levels = 1u;
    rt_desc.array_length = 1u;
    rt_desc.texture_type = 2u;
    rt_desc.usage = 1u | 4u;
    auto rt = dev->new_texture(rt_desc);

    std::vector<std::shared_ptr<runtime::SnapBuffer>> bufs;
    std::vector<std::shared_ptr<runtime::SnapTexture>> texs;
    bufs.reserve(256u);
    texs.reserve(256u);
    for (size_t i = 0u; i < 256u; ++i) {
        bufs.push_back(dev->new_buffer(4096u, 0u));
        texs.push_back(dev->new_texture(rt_desc));
    }

    a750::SamplerDesc sd{};
    auto samp = dev->new_sampler(sd);

    auto rpipe_steady = make_bench_rpipe(*dev, 8u, 8u, true);
    auto rpipe_churn = make_bench_rpipe(*dev, 8u, 8u, true);
    auto cpipe = make_bench_cpipe(*dev);

    bench_render_draw_steady(*dev, rpipe_steady, rt, bufs, texs, samp, 200);
    bench_render_draw_churn(*dev, rpipe_churn, rt, bufs, texs, samp, 100);
    bench_compute_dispatch(*dev, cpipe, bufs, texs, 300);
    bench_flush_tracked(*dev, bufs, 200);
    bench_small_handle_set(500);
    return 0;
}
