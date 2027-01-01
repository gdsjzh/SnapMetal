#pragma once

#include "snapmetal/a750_hw.hpp"

#include <cstdint>

namespace snapmetal::a750::regs {

/// Verified Adreno 750 (`a7xx_gen3`) register offsets from Mesa `a6xx.xml`.

// CP (Command Processor) always-on 64-bit hardware timestamp counter (A6XX-A7XX)
inline constexpr uint16_t kCpAlwaysOnCounterLo = 0x0980; // 64-bit (0x0980..0x0981), readable via CP_REG_TO_MEM
inline constexpr uint16_t kCpAlwaysOnContextLo = 0x0982; // 64-bit (0x0982..0x0983)

// VSC (Visibility Stream Compressor) A6XX-A7XX binning registers
inline constexpr uint16_t kVscBinSize = 0x0c02;
inline constexpr uint16_t kVscSizeBaseLo = 0x0c03;
inline constexpr uint16_t kVscExpandedBinCntl = 0x0c06;
inline constexpr uint16_t kVscPipeConfigBase = 0x0c10;        // 32 pipes (0x0c10..0x0c2f)
inline constexpr uint16_t kVscPipeDataPrimBaseLo = 0x0c30;    // 64-bit base
inline constexpr uint16_t kVscPipeDataPrimStride = 0x0c32;
inline constexpr uint16_t kVscPipeDataPrimLength = 0x0c33;
inline constexpr uint16_t kVscPipeDataDrawBaseLo = 0x0c34;    // 64-bit base
inline constexpr uint16_t kVscPipeDataDrawStride = 0x0c36;
inline constexpr uint16_t kVscPipeDataDrawLength = 0x0c37;
inline constexpr uint16_t kVscChannelVisibilityBase = 0x0c38; // 32 regs (0x0c38..0x0c57)
inline constexpr uint16_t kVscUnknown0D08 = 0x0d08;           // A7XX-

// UCHE (Unified L2 Cache) registers
inline constexpr uint16_t kUcheWriteThruBaseLo = 0x0e07;
inline constexpr uint16_t kUcheTrapBaseLo = 0x0e09;
inline constexpr uint16_t kUcheGmemRangeMinLo = 0x0e0b;
inline constexpr uint16_t kUcheGmemRangeMaxLo = 0x0e0d;
inline constexpr uint16_t kUcheUnknown0E10 = 0x0e10;
inline constexpr uint16_t kUcheUnknown0E11 = 0x0e11;
inline constexpr uint16_t kUcheUnknown0E12 = 0x0e12;
inline constexpr uint16_t kUcheCacheWays = 0x0e17;

// SP / HLSQ initialization registers
inline constexpr uint16_t kSpUnknown0CE2Lo = 0x0ce2;
inline constexpr uint16_t kSpUnknown0CE4Lo = 0x0ce4;
inline constexpr uint16_t kSpUnknown0CE6Lo = 0x0ce6;
inline constexpr uint16_t kSpUnknownAB01 = 0xab01;
inline constexpr uint16_t kSpHlsqModeCntl = 0xab02;
inline constexpr uint16_t kSpUnknownAB22 = 0xab22;
inline constexpr uint16_t kSpDbgEcoCntl = 0xae00;
inline constexpr uint16_t kSpChickenBits = 0xae03;
inline constexpr uint16_t kSpIsdbCntl = 0xae06;
inline constexpr uint16_t kSpChickenBits1 = 0xae08;
inline constexpr uint16_t kSpChickenBits2 = 0xae09;
inline constexpr uint16_t kSpChickenBits3 = 0xae0a;
inline constexpr uint16_t kSpUnknownAE6A = 0xae6a;
inline constexpr uint16_t kSpHlsqTimeoutThresholdDp = 0xae6b;
inline constexpr uint16_t kSpHlsqDbgEcoCntl = 0xae6c;
inline constexpr uint16_t kSpHlsqDbgEcoCntl1 = 0xae73;
inline constexpr uint16_t kSpPsOutputConstCntl = 0xaa02;
inline constexpr uint16_t kSpPsOutputConstMask = 0xaa03;
inline constexpr uint16_t kSpUpdateCntl = 0xab1f;
inline constexpr uint16_t kSpUnknownB310 = 0xb310;

// GRAS / VPC / VFD / PC / TPL1 initialization registers
inline constexpr uint16_t kGrasRotationCntl = 0x80a7;
inline constexpr uint16_t kGrasDbgEcoCntl = 0x8600;
inline constexpr uint16_t kVpcDbgEcoCntl = 0x9600;
inline constexpr uint16_t kVpcLbModeCntl = 0x9602;
inline constexpr uint16_t kVpcFlatshadeModeCntl = 0x960a;
inline constexpr uint16_t kPcModeCntl = 0x9804;
inline constexpr uint16_t kPcDbgEcoCntl = 0x9e00;
inline constexpr uint16_t kPcUnknown9E24 = 0x9e24;
inline constexpr uint16_t kPcContextSwitchGfxPreemptionMode = 0x9e72;
inline constexpr uint16_t kVfdDbgEcoCntl = 0xa600;
inline constexpr uint16_t kTpl1DbgEcoCntl = 0xb600;

// RB (Render Backend) core, CCU & resolve registers
inline constexpr uint16_t kRbRbpCntl = 0x8e01;
inline constexpr uint16_t kRbDbgEcoCntl = 0x8e04;
inline constexpr uint16_t kRbCcuDbgEcoCntl = 0x8e06;
inline constexpr uint16_t kRbCcuCntl = 0x8e07;
inline constexpr uint16_t kRbUnknown8E09 = 0x8e09;
inline constexpr uint16_t kRbCcuCacheCntl = 0x88e5; // A7XX
inline constexpr uint16_t kRbLrzCntl = 0x8898;
inline constexpr uint16_t kRbLrzCntl2 = 0x8899;

// 3D Graphics Pipeline (GRAS / RB / VPC / PC / VFD / SP_VS / SP_PS / TPL1) A7XX registers
// Verified against a6xx.xml and checked against a730_protect_regs (none protected).
inline constexpr uint16_t kGrasClCntl = 0x8000;
inline constexpr uint16_t kGrasClVsClipCullDistance = 0x8001;
inline constexpr uint16_t kGrasClArraySize = 0x8004;
inline constexpr uint16_t kGrasClInterpCntl = 0x8005;
inline constexpr uint16_t kGrasClGuardbandClipAdj = 0x8006;
inline constexpr uint16_t kGrasLrzCbCntl = 0x8007; // A7XX
inline constexpr uint16_t kGrasBinFoveat = 0x8008;
inline constexpr uint16_t kGrasClViewportBase = 0x8010;       // stride 6 * 16
inline constexpr uint16_t kGrasClViewportZClampBase = 0x8070; // stride 2 * 16
inline constexpr uint16_t kGrasSuCntl = 0x8090;
inline constexpr uint16_t kGrasSuPointMinmax = 0x8091;
inline constexpr uint16_t kGrasSuPointSize = 0x8092;
inline constexpr uint16_t kGrasSuDepthPlaneCntl = 0x8094;
inline constexpr uint16_t kGrasSuPolyOffsetScale = 0x8095;
inline constexpr uint16_t kGrasSuPolyOffsetOffset = 0x8096;
inline constexpr uint16_t kGrasSuPolyOffsetClamp = 0x8097;
inline constexpr uint16_t kGrasSuDepthBufferInfo = 0x8098;
inline constexpr uint16_t kGrasSuConservativeRasCntl = 0x8099;
inline constexpr uint16_t kGrasSuVsSivCntl = 0x809b;
inline constexpr uint16_t kGrasScCntl = 0x80a0;
inline constexpr uint16_t kGrasScBinCntl = 0x80a1;
inline constexpr uint16_t kGrasScRasMsaaCntl = 0x80a2;
inline constexpr uint16_t kGrasScDestMsaaCntl = 0x80a3;
inline constexpr uint16_t kGrasScMsaaSamplePosCntl = 0x80a4;    // bit 1 = LOCATION_ENABLE
inline constexpr uint16_t kGrasScProgrammableMsaaPos0 = 0x80a5; // samples 0..3 (4b signed fixed radix 4)
inline constexpr uint16_t kGrasScProgrammableMsaaPos1 = 0x80a6; // samples 4..7 (4b signed fixed radix 4)
inline constexpr uint16_t kGrasSampleConfig = kGrasScMsaaSamplePosCntl;
inline constexpr uint16_t kGrasSampleLocation0 = kGrasScProgrammableMsaaPos0;
inline constexpr uint16_t kGrasSampleLocation1 = kGrasScProgrammableMsaaPos1;
inline constexpr uint16_t kGrasScScreenScissorCntl = 0x80af;
inline constexpr uint16_t kGrasScScreenScissorBase = 0x80b0;
inline constexpr uint16_t kGrasScViewportScissorBase = 0x80d0;
inline constexpr uint16_t kGrasScWindowScissorTl = 0x80f0;
inline constexpr uint16_t kGrasScWindowScissorBr = 0x80f1;
inline constexpr uint16_t kGrasLrzCntl = 0x8100;
inline constexpr uint16_t kGrasLrzPsInputCntl = 0x8101;
inline constexpr uint16_t kGrasLrzMrtBufferInfo0 = 0x8102;
inline constexpr uint16_t kGrasLrzBufferBaseLo = 0x8103;
inline constexpr uint16_t kGrasLrzBufferPitch = 0x8105;
inline constexpr uint16_t kGrasLrzFastClearBufferBaseLo = 0x8106;
inline constexpr uint16_t kGrasLrzPsSamplefreqCntl = 0x8109;
inline constexpr uint16_t kGrasLrzDepthView = 0x810a;
inline constexpr uint16_t kGrasLrzCntl2 = 0x810b;
inline constexpr uint16_t kGrasModeCntl = 0x8110;
inline constexpr uint16_t kGrasLrzDepthClear = 0x8111;       // A7XX
inline constexpr uint16_t kGrasLrzDepthBufferInfo = 0x8113;  // A7XX
inline constexpr uint16_t kGrasSuDepthCntl = 0x8114;
inline constexpr uint16_t kGrasSuStencilCntl = 0x8115;
inline constexpr uint16_t kGrasSuRenderCntl = 0x8116;

inline constexpr uint16_t kRbCntl = 0x8800;
inline constexpr uint16_t kRbRenderCntl = 0x8801;
inline constexpr uint16_t kRbRasMsaaCntl = 0x8802;
inline constexpr uint16_t kRbDestMsaaCntl = 0x8803;
inline constexpr uint16_t kRbMsaaSamplePosCntl = 0x8804;    // bit 1 = LOCATION_ENABLE
inline constexpr uint16_t kRbProgrammableMsaaPos0 = 0x8805; // samples 0..3
inline constexpr uint16_t kRbProgrammableMsaaPos1 = 0x8806; // samples 4..7
inline constexpr uint16_t kRbSampleConfig = kRbMsaaSamplePosCntl;
inline constexpr uint16_t kRbSampleLocation0 = kRbProgrammableMsaaPos0;
inline constexpr uint16_t kRbSampleLocation1 = kRbProgrammableMsaaPos1;
inline constexpr uint16_t kRbInterpCntl = 0x8809;
inline constexpr uint16_t kRbPsInputCntl = 0x880a;
inline constexpr uint16_t kRbPsOutputCntl = 0x880b;
inline constexpr uint16_t kRbPsMrtCntl = 0x880c;
inline constexpr uint16_t kRbPsOutputMask = 0x880d;
inline constexpr uint16_t kRbDitherCntl = 0x880e;
inline constexpr uint16_t kRbSrgbCntl = 0x880f;
inline constexpr uint16_t kRbPsSamplefreqCntl = 0x8810;
inline constexpr uint16_t kRbModeCntl = 0x8811;
inline constexpr uint16_t kRbBufferCntl = 0x8812;
inline constexpr uint16_t kRbUnknown8818 = 0x8818;
inline constexpr uint16_t kRbMrtBase = 0x8820; // stride 8 per RT [0..7]
inline constexpr uint16_t kRbBlendRedF32 = 0x8860;
inline constexpr uint16_t kRbBlendGreenF32 = 0x8861;
inline constexpr uint16_t kRbBlendBlueF32 = 0x8862;
inline constexpr uint16_t kRbBlendAlphaF32 = 0x8863;
inline constexpr uint16_t kRbAlphaTestCntl = 0x8864;
inline constexpr uint16_t kRbBlendCntl = 0x8865;
inline constexpr uint16_t kRbDepthPlaneCntl = 0x8870;
inline constexpr uint16_t kRbDepthCntl = 0x8871;
inline constexpr uint16_t kRbDepthBufferInfo = 0x8872;
inline constexpr uint16_t kRbDepthBufferPitch = 0x8873;
inline constexpr uint16_t kRbDepthBufferArrayPitch = 0x8874;
inline constexpr uint16_t kRbDepthBufferBaseLo = 0x8875;
inline constexpr uint16_t kRbDepthGmemBase = 0x8877;
inline constexpr uint16_t kRbDepthBoundMin = 0x8878;
inline constexpr uint16_t kRbDepthBoundMax = 0x8879;
inline constexpr uint16_t kRbStencilCntl = 0x8880;
inline constexpr uint16_t kRbStencilBufferInfo = 0x8881;
inline constexpr uint16_t kRbStencilBufferPitch = 0x8882;
inline constexpr uint16_t kRbStencilBufferArrayPitch = 0x8883;
inline constexpr uint16_t kRbStencilBufferBaseLo = 0x8884;
inline constexpr uint16_t kRbStencilGmemBase = 0x8886;
inline constexpr uint16_t kRbStencilRefCntl = 0x8887;
inline constexpr uint16_t kRbStencilMask = 0x8888;
inline constexpr uint16_t kRbStencilWriteMask = 0x8889;
inline constexpr uint16_t kRbWindowOffset = 0x8890;
inline constexpr uint16_t kRbSampleCounterCntl = 0x8891; // bit 0=DISABLE, bit 1=COPY
inline constexpr uint16_t kRbSampleCountControl = 0x8891;
inline constexpr uint16_t kRbViewportZClampMin = 0x88c0;
inline constexpr uint16_t kRbViewportZClampMax = 0x88c1;
inline constexpr uint16_t kRbClearTarget = 0x88e4;
inline constexpr uint16_t kRbBinFoveat = 0x88f5;
inline constexpr uint16_t kRbDepthFlagBufferBaseLo = 0x8900;
inline constexpr uint16_t kRbDepthFlagBufferPitch = 0x8902;
inline constexpr uint16_t kRbColorFlagBufferBase = 0x8903;  // stride 3 * 8 (baseLo, baseHi, pitch)
inline constexpr uint16_t kRbSampleCounterBaseLo = 0x8927;  // 64-bit 16B-aligned OQ base (A6XX..A730; A740+/A750 uses CP_EVENT_WRITE7::WRITE_SAMPLE_COUNT)
inline constexpr uint16_t kRbSampleCountAddrLo = 0x8927;

inline constexpr uint16_t kVpcVsClipCullCntl = 0x9101;
inline constexpr uint16_t kVpcVsSivCntl = 0x9104;
inline constexpr uint16_t kVpcRastStreamCntl = 0x9107;
inline constexpr uint16_t kVpcRastCntl = 0x9108;
inline constexpr uint16_t kVpcPcCntl = 0x9109;
inline constexpr uint16_t kVpcStereoRenderingViewmask = 0x910b;
inline constexpr uint16_t kVpcStereoRenderingCntl = 0x910c;
inline constexpr uint16_t kVpcVaryingInterpModeBase = 0x9200;    // 8 regs
inline constexpr uint16_t kVpcVaryingReplaceModeBase = 0x9208;   // 8 regs
inline constexpr uint16_t kVpcVaryingLmTransferCntlBase = 0x9212; // 4 regs
inline constexpr uint16_t kVpcReplaceModeCntl = 0x9236;
inline constexpr uint16_t kVpcRotationCntl = 0x9300;
inline constexpr uint16_t kVpcVsCntl = 0x9301;
inline constexpr uint16_t kVpcGsCntl = 0x9302;
inline constexpr uint16_t kVpcDsCntl = 0x9303;
inline constexpr uint16_t kVpcPsCntl = 0x9304;
inline constexpr uint16_t kVpcSoCntl = 0x9305;
inline constexpr uint16_t kVpcSoOverride = 0x9306;
inline constexpr uint16_t kVpcPsRastCntl = 0x9307;
inline constexpr uint16_t kVpcAttrBufGmemSize = 0x9308;
inline constexpr uint16_t kVpcAttrBufGmemBase = 0x9309;
inline constexpr uint16_t kVpcUnknownCntl = 0x930a;
inline constexpr uint16_t kVpcVsClipCullCntlV2 = 0x9311;
inline constexpr uint16_t kVpcVsSivCntlV2 = 0x9314;
inline constexpr uint16_t kVpcRastStreamCntlV2 = 0x9317;

inline constexpr uint16_t kPcRestartIndex = 0x9803;
inline constexpr uint16_t kPcPsCntl = 0x9806;
inline constexpr uint16_t kPcDgenSoOverride = 0x9807;
inline constexpr uint16_t kPcDgenSoCntl = 0x9808;
inline constexpr uint16_t kPcDgenRastCntl = 0x9809;
inline constexpr uint16_t kPcDgenSuConservativeRasCntl = 0x980a;
inline constexpr uint16_t kPcCntl = 0x9b00;
inline constexpr uint16_t kPcVsCntl = 0x9b01;
inline constexpr uint16_t kPcGsCntl = 0x9b02;
inline constexpr uint16_t kPcHsCntl = 0x9b03;
inline constexpr uint16_t kPcDsCntl = 0x9b04;
inline constexpr uint16_t kPcStereoRenderingCntl = 0x9b07;
inline constexpr uint16_t kPcStereoRenderingViewmask = 0x9b08;
inline constexpr uint16_t kPcAttrBufGmemSize = 0x9b09;

inline constexpr uint16_t kVfdCntl0 = 0xa000;
inline constexpr uint16_t kVfdCntl1 = 0xa001;
inline constexpr uint16_t kVfdCntl2 = 0xa002;
inline constexpr uint16_t kVfdCntl3 = 0xa003;
inline constexpr uint16_t kVfdCntl4 = 0xa004;
inline constexpr uint16_t kVfdCntl5 = 0xa005;
inline constexpr uint16_t kVfdCntl6 = 0xa006;
inline constexpr uint16_t kVfdRenderMode = 0xa007;
inline constexpr uint16_t kVfdStereoRenderingCntl = 0xa008;
inline constexpr uint16_t kVfdModeCntl = 0xa009;
inline constexpr uint16_t kVfdIndexOffset = 0xa00e;
inline constexpr uint16_t kVfdInstanceStartOffset = 0xa00f;
inline constexpr uint16_t kVfdVertexBufferBase = 0xa010; // stride 4 * 32
inline constexpr uint16_t kVfdFetchInstrBase = 0xa090;   // stride 2 * 32
inline constexpr uint16_t kVfdDestCntlBase = 0xa0d0;    // stride 1 * 32

inline constexpr uint16_t kSpVsCntl0 = 0xa800;
inline constexpr uint16_t kSpVsOutputCntl = 0xa802;
inline constexpr uint16_t kSpVsOutputBase = 0xa803;   // 16 regs
inline constexpr uint16_t kSpVsVpcDestBase = 0xa813;  // 8 regs
inline constexpr uint16_t kSpVsProgramCounterOffset = 0xa81b;
inline constexpr uint16_t kSpVsBaseLo = 0xa81c;
inline constexpr uint16_t kSpVsPvtMemParam = 0xa81e;
inline constexpr uint16_t kSpVsPvtMemBaseLo = 0xa81f;
inline constexpr uint16_t kSpVsPvtMemSize = 0xa821;
inline constexpr uint16_t kSpVsTsize = 0xa822;
inline constexpr uint16_t kSpVsConfig = 0xa823;
inline constexpr uint16_t kSpVsInstrSize = 0xa824;
inline constexpr uint16_t kSpVsPvtMemStackOffset = 0xa825;
inline constexpr uint16_t kSpVsConstConfig = 0xa827;
inline constexpr uint16_t kSpVsVgsCntl = 0xa82d;
inline constexpr uint16_t kSpHsVgsCntl = 0xa82f;
inline constexpr uint16_t kSpHsConfig = 0xa83b;
inline constexpr uint16_t kSpHsConstConfig = 0xa83f;
inline constexpr uint16_t kSpDsConfig = 0xa863;
inline constexpr uint16_t kSpDsConstConfig = 0xa867;
inline constexpr uint16_t kSpDsVgsCntl = 0xa868;
inline constexpr uint16_t kSpGsConfig = 0xa894;
inline constexpr uint16_t kSpGsConstConfig = 0xa898;
inline constexpr uint16_t kSpGsVgsCntl = 0xa899;
inline constexpr uint16_t kSpVsSamplerBaseLo = 0xa8a0;
inline constexpr uint16_t kSpVsTexMemObjBaseLo = 0xa8a8;

inline constexpr uint16_t kSpPsCntl0 = 0xa980;
inline constexpr uint16_t kSpPsProgramCounterOffset = 0xa982;
inline constexpr uint16_t kSpPsBaseLo = 0xa983;
inline constexpr uint16_t kSpPsPvtMemParam = 0xa985;
inline constexpr uint16_t kSpPsPvtMemBaseLo = 0xa986;
inline constexpr uint16_t kSpPsPvtMemSize = 0xa988;
inline constexpr uint16_t kSpBlendCntl = 0xa989;
inline constexpr uint16_t kSpSrgbCntl = 0xa98a;
inline constexpr uint16_t kSpPsOutputMask = 0xa98b;
inline constexpr uint16_t kSpPsOutputCntl = 0xa98c;
inline constexpr uint16_t kSpPsMrtCntl = 0xa98d;
inline constexpr uint16_t kSpPsOutputBase = 0xa98e; // 8 regs
inline constexpr uint16_t kSpPsMrtBase = 0xa996;    // 8 regs
inline constexpr uint16_t kSpPsInitialTexLoadCntl = 0xa99e;
inline constexpr uint16_t kSpPsInitialTexLoadBase = 0xa99f;
inline constexpr uint16_t kSpPsTsize = 0xa9a7;
inline constexpr uint16_t kSpUnknownA9A8 = 0xa9a8;
inline constexpr uint16_t kSpPsPvtMemStackOffset = 0xa9a9;
inline constexpr uint16_t kSpRenderCntl = 0xa9aa;
inline constexpr uint16_t kSpPsHysteresis = 0xa9ab;
inline constexpr uint16_t kSpDitherCntl = 0xa9ac;
inline constexpr uint16_t kSpPsCntl1 = 0xa9ae;
inline constexpr uint16_t kSpCsVgsCntl = 0xa9c5;
inline constexpr uint16_t kSpPsWaveCntl = 0xa9c6;
inline constexpr uint16_t kSpLbParamLimit = 0xa9c7;
inline constexpr uint16_t kSpRegProgId0 = 0xa9c8;
inline constexpr uint16_t kSpRegProgId1 = 0xa9c9;
inline constexpr uint16_t kSpRegProgId2 = 0xa9ca;
inline constexpr uint16_t kSpRegProgId3 = 0xa9cb;
inline constexpr uint16_t kSpPsSamplerBaseLo = 0xa9e0;
inline constexpr uint16_t kSpPsTexMemObjBaseLo = 0xa9e4;
inline constexpr uint16_t kSpPsVgsCntl = 0xaa01;
inline constexpr uint16_t kSpModeCntl = 0xab00;
inline constexpr uint16_t kSpPsConstConfig = 0xab03;
inline constexpr uint16_t kSpPsConfig = 0xab04;
inline constexpr uint16_t kSpPsInstrSize = 0xab05;
inline constexpr uint16_t kSpGfxBindlessInvalidate = 0xab08; // A7XX
inline constexpr uint16_t kSpGfxBindlessBase = 0xab0a;       // A7XX: stride 2, 8 entries (0xab0a..0xab19)
inline constexpr uint16_t kSpWindowOffset = 0xab21;
inline constexpr uint16_t kSpGfxUavBaseLo = 0xab1a;
inline constexpr uint16_t kSpGfxUsize = 0xab20;
inline constexpr uint16_t kSpNcModeCntl2 = 0xae04;
inline constexpr uint16_t kSpPerfctrShaderMask = 0xae0f;

inline constexpr uint16_t kTpl1CsBorderColorBaseLo = 0xb180;
inline constexpr uint16_t kTpl1PsRotationCntl = 0xb182;
inline constexpr uint16_t kTpl1PsSwizzleCntl = 0xb183;
inline constexpr uint16_t kTpl1RasMsaaCntl = 0xb300;
inline constexpr uint16_t kTpl1DestMsaaCntl = 0xb301;
inline constexpr uint16_t kTpl1GfxBorderColorBaseLo = 0xb302;
inline constexpr uint16_t kTpl1MsaaSamplePosCntl = 0xb304;    // bit 1 = LOCATION_ENABLE
inline constexpr uint16_t kTpl1ProgrammableMsaaPos0 = 0xb305; // samples 0..3
inline constexpr uint16_t kTpl1ProgrammableMsaaPos1 = 0xb306; // samples 4..7
inline constexpr uint16_t kSpTpSampleConfig = kTpl1MsaaSamplePosCntl;
inline constexpr uint16_t kSpTpSampleLocation0 = kTpl1ProgrammableMsaaPos0;
inline constexpr uint16_t kSpTpSampleLocation1 = kTpl1ProgrammableMsaaPos1;
inline constexpr uint16_t kTpl1WindowOffset = 0xb307;
inline constexpr uint16_t kTpl1ModeCntl = 0xb309;

// 2D Blit Engine (`GRAS_A2D_*`, `RB_A2D_*`, `SP_A2D_*`, `TPL1_A2D_*`) A7XX registers
inline constexpr uint16_t kGrasA2dBltCntl = 0x8400;
inline constexpr uint16_t kGrasA2dSrcXmin = 0x8401;
inline constexpr uint16_t kGrasA2dSrcXmax = 0x8402;
inline constexpr uint16_t kGrasA2dSrcYmin = 0x8403;
inline constexpr uint16_t kGrasA2dSrcYmax = 0x8404;
inline constexpr uint16_t kGrasA2dDestTl = 0x8405;
inline constexpr uint16_t kGrasA2dDestBr = 0x8406;

inline constexpr uint16_t kRbA2dBltCntl = 0x8c00;
inline constexpr uint16_t kRbA2dPixelCntl = 0x8c01;
inline constexpr uint16_t kRbA2dDestBufferInfo = 0x8c17;
inline constexpr uint16_t kRbA2dDestBufferBaseLo = 0x8c18;
inline constexpr uint16_t kRbA2dDestBufferPitch = 0x8c1a;
inline constexpr uint16_t kRbA2dDestFlagBufferBaseLo = 0x8c20;
inline constexpr uint16_t kRbA2dDestFlagBufferPitch = 0x8c22;
inline constexpr uint16_t kRbA2dClearColorDw0 = 0x8c2c;
inline constexpr uint16_t kRbA2dDestBufferArrayPitch = 0x8c34;

inline constexpr uint16_t kSpA2dOutputInfo = 0xa9bf;  // A7XX
inline constexpr uint16_t kTpl1A2dWindowOffset = 0xb2d1; // A7XX
inline constexpr uint16_t kTpl1A2dBltCntl = 0xb2d2;  // A7XX

inline constexpr uint16_t kRbResolveCntl0 = 0x88d0;
inline constexpr uint16_t kRbResolveCntl1 = 0x88d1;
inline constexpr uint16_t kRbResolveCntl2 = 0x88d2;
inline constexpr uint16_t kRbResolveCntl3 = 0x88d3;
inline constexpr uint16_t kRbResolveWindowOffset = 0x88d4;
inline constexpr uint16_t kRbResolveGmemBufferInfo = 0x88d5;
inline constexpr uint16_t kRbResolveGmemBufferBase = 0x88d6;
inline constexpr uint16_t kRbResolveSystemBufferInfo = 0x88d7;
inline constexpr uint16_t kRbResolveSystemBufferBaseLo = 0x88d8;
inline constexpr uint16_t kRbResolveSystemBufferPitch = 0x88da;
inline constexpr uint16_t kRbResolveSystemBufferArrayPitch = 0x88db;
inline constexpr uint16_t kRbResolveSystemFlagBufferBaseLo = 0x88dc;
inline constexpr uint16_t kRbResolveSystemFlagBufferPitch = 0x88de;
inline constexpr uint16_t kRbResolveClearColorDw0 = 0x88df;
inline constexpr uint16_t kRbResolveClearColorDw1 = 0x88e0;
inline constexpr uint16_t kRbResolveClearColorDw2 = 0x88e1;
inline constexpr uint16_t kRbResolveClearColorDw3 = 0x88e2;
inline constexpr uint16_t kRbResolveOperation = 0x88e3;

// Compute Shader (SP_CS_*) A7xx registers
inline constexpr uint16_t kSpCsCntl0 = 0xa9b0;
inline constexpr uint16_t kSpCsCntl1 = 0xa9b1;
inline constexpr uint16_t kSpCsBooleanCfMask = 0xa9b2;
inline constexpr uint16_t kSpCsProgramCounterOffset = 0xa9b3;
inline constexpr uint16_t kSpCsBaseLo = 0xa9b4;
inline constexpr uint16_t kSpCsPvtMemParam = 0xa9b6;
inline constexpr uint16_t kSpCsPvtMemBaseLo = 0xa9b7;
inline constexpr uint16_t kSpCsPvtMemSize = 0xa9b9;
inline constexpr uint16_t kSpCsTsize = 0xa9ba;
inline constexpr uint16_t kSpCsConfig = 0xa9bb;
inline constexpr uint16_t kSpCsInstrSize = 0xa9bc;
inline constexpr uint16_t kSpCsPvtMemStackOffset = 0xa9bd;
inline constexpr uint16_t kSpCsHysteresis = 0xa9be;
inline constexpr uint16_t kSpCsBindlessInvalidate = 0xa9c0; // A7XX
inline constexpr uint16_t kSpCsWieCntl0 = 0xa9c2;
inline constexpr uint16_t kSpCsWieCntl1 = 0xa9c3;
inline constexpr uint16_t kSpCsConstConfig = 0xa9cd;
inline constexpr uint16_t kSpCsUsize = 0xaa00;
inline constexpr uint16_t kSpCsNdrange0 = 0xa9d4;
inline constexpr uint16_t kSpCsNdrange1 = 0xa9d5;
inline constexpr uint16_t kSpCsNdrange2 = 0xa9d6;
inline constexpr uint16_t kSpCsNdrange3 = 0xa9d7;
inline constexpr uint16_t kSpCsNdrange4 = 0xa9d8;
inline constexpr uint16_t kSpCsNdrange5 = 0xa9d9;
inline constexpr uint16_t kSpCsNdrange6 = 0xa9da;
inline constexpr uint16_t kSpCsWgeCntl = 0xa9db;
inline constexpr uint16_t kSpCsKernelGroupX = 0xa9dc;
inline constexpr uint16_t kSpCsKernelGroupY = 0xa9dd;
inline constexpr uint16_t kSpCsKernelGroupZ = 0xa9de;
inline constexpr uint16_t kSpCsNdrange7 = 0xa9df;
inline constexpr uint16_t kSpCsSamplerBaseLo = 0xa9e2;
inline constexpr uint16_t kSpCsTexMemObjBaseLo = 0xa9e6;
inline constexpr uint16_t kSpCsBindlessBase = 0xa9e8; // A7XX: stride 2, 8 entries (0xa9e8..0xa9f7)
inline constexpr uint16_t kSpCsUavBaseLo = 0xa9f8;    // A7XX-

/// Verified `FD750` `raw_magic_regs` sequence (37 register writes).
/// Note: `UCHE_CACHE_WAYS` (`0x0e17`) keeps bit 23 (`0x00800000`) programmed by A750 KMD init.
inline constexpr RegInitPair kFd750RawMagicRegs[37] = {
    {kUcheCacheWays, 0x00800000u},
    {kUcheUnknown0E10, 0x00000000u},
    {kUcheUnknown0E11, 0x00000080u},
    {kSpChickenBits, 0x10000400u},
    {kSpChickenBits1, 0x00400000u},
    // Bit 30 (`INDEPENDENT_ICACHE_MISS`, A750-specific): let each wave handle icache misses
    // independently instead of stalling all co-resident SP waves during large shaders (glass_sdf_cr).
    {kSpChickenBits2, 0x40431800u},
    {kSpChickenBits3, 0x00800000u},
    {kSpHlsqDbgEcoCntl, 0x00000000u},
    {kSpDbgEcoCntl, 0x10000000u},
    {kPcModeCntl, 0x00003f1fu},
    {kPcDbgEcoCntl, 0x00100000u},
    {kPcUnknown9E24, 0x01585600u},
    {kVfdDbgEcoCntl, 0x00008000u},
    {kSpIsdbCntl, 0x00000000u},
    {kSpUnknownAE6A, 0x00000000u},
    {kSpHlsqTimeoutThresholdDp, 0x00000080u},
    {kSpHlsqDbgEcoCntl1, 0x00000000u},
    {kSpHlsqModeCntl, 0x00000000u},
    {kSpUnknownAB01, 0x00000000u},
    {kSpUnknownAB22, 0x00000000u},
    {kSpUnknownB310, 0x00000000u},
    {kSpUnknown0CE2Lo, 0x00000000u},
    {static_cast<uint16_t>(kSpUnknown0CE2Lo + 1u), 0x00000000u},
    {kSpUnknown0CE4Lo, 0x00000000u},
    {static_cast<uint16_t>(kSpUnknown0CE4Lo + 1u), 0x00000000u},
    {kSpUnknown0CE6Lo, 0x00000000u},
    {static_cast<uint16_t>(kSpUnknown0CE6Lo + 1u), 0x00000000u},
    {kGrasRotationCntl, 0x00000000u},
    {kGrasDbgEcoCntl, 0x00004800u},
    {kRbLrzCntl2, 0x00000000u},
    {kRbCcuDbgEcoCntl, 0x02082000u},
    {kVpcFlatshadeModeCntl, 0x00000001u},
    {kSpPsOutputConstCntl, 0x00000000u},
    {kSpPsOutputConstMask, 0x00000000u},
    {kTpl1DbgEcoCntl, 0x11100000u},
    {kVpcDbgEcoCntl, 0x02000000u},
    {kUcheUnknown0E12, 0x40000000u},
};

} // namespace snapmetal::a750::regs
