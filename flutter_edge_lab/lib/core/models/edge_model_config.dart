import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_edge_ai_litertlm/flutter_edge_ai_litertlm.dart';

/// Runtime acceleration & modality settings for on-device LiteRT-LM inference.
class EdgeRuntimeSettings {
  const EdgeRuntimeSettings({
    this.preferredBackend = PreferredBackend.gpu,
    this.maxTokens = 4096,
    this.supportImage = true,
    this.supportAudio = true,
    this.enableThinking = false,
  });

  final PreferredBackend preferredBackend;
  final int maxTokens;
  final bool supportImage;
  final bool supportAudio;
  final bool enableThinking;

  EdgeRuntimeSettings copyWith({
    PreferredBackend? preferredBackend,
    int? maxTokens,
    bool? supportImage,
    bool? supportAudio,
    bool? enableThinking,
  }) {
    return EdgeRuntimeSettings(
      preferredBackend: preferredBackend ?? this.preferredBackend,
      maxTokens: maxTokens ?? this.maxTokens,
      supportImage: supportImage ?? this.supportImage,
      supportAudio: supportAudio ?? this.supportAudio,
      enableThinking: enableThinking ?? this.enableThinking,
    );
  }
}

/// Installable on-device LiteRT-LM language model profile (Gemma 4 & MedGemma 2).
class EdgeModelProfile {
  const EdgeModelProfile({
    required this.id,
    required this.title,
    required this.subtitle,
    required this.approxSizeLabel,
    required this.recommendedHardware,
    this.variant,
    this.hfRepo,
    this.hfFile,
    this.modelType = ModelType.gemma4,
    this.requiresHfToken = false,
    this.isMedical = false,
    this.licenseLabel = 'Apache 2.0',
  }) : assert(variant != null || hfRepo != null);

  final String id;
  final String title;
  final String subtitle;
  final String approxSizeLabel;
  final String recommendedHardware;
  final LiteRtLmVariant? variant;
  final String? hfRepo;
  final String? hfFile;
  final ModelType modelType;
  final bool requiresHfToken;
  final bool isMedical;
  final String licenseLabel;

  /// Official on-device Gemma 4 & MedGemma 2 LiteRT-LM builds.
  static List<EdgeModelProfile> get defaults => [
        EdgeModelProfile(
          id: 'medgemma-2-e4b',
          title: 'MedGemma 2 E4B (Orvosi & Biomedikai Edge)',
          subtitle:
              'Gemma 4 E4B alapú egészségügyi modell · szöveg + orvosi kép (röntgen, EKG, patológia, bőr) + hang + natív tool calling & Thinking Mode',
          approxSizeLabel: '~4–5 GB RAM (4/8-bit .litertlm)',
          recommendedHardware: '12+ GB RAM · GPU (DX12/Vulkan/Metal) vagy CPU · HF token szükséges',
          hfRepo: 'litert-community/medgemma-2-e4b-it-litert-lm',
          hfFile: 'medgemma-2-e4b-it.litertlm',
          modelType: ModelType.gemma4,
          requiresHfToken: true,
          isMedical: true,
          licenseLabel: 'HAI-DEF Terms of Use',
        ),
        EdgeModelProfile(
          id: 'gemma-4-e2b',
          title: 'Gemma 4 E2B (Ultra-gyors Edge)',
          subtitle:
              'Általános multimodális modell (szöveg + kép + hang + tool calling) · Apache 2.0, nem kell HF token',
          approxSizeLabel: '~2.6 GB (.litertlm)',
          recommendedHardware: '6–8+ GB RAM · Laptop, mobil, Intel NPU / GPU / CPU',
          variant: LiteRtLmModels.gemma4E2bIt.generic,
          modelType: ModelType.gemma4,
          licenseLabel: 'Apache 2.0',
        ),
        EdgeModelProfile(
          id: 'gemma-4-e4b',
          title: 'Gemma 4 E4B (Magasabb minőségű Edge)',
          subtitle:
              'Nagyobb tudású általános Gemma 4 modell (szöveg + kép + hang + tool calling) · Apache 2.0, nem kell HF token',
          approxSizeLabel: '~3.7 GB (.litertlm)',
          recommendedHardware: '12–16+ GB RAM · GPU (DX12/Vulkan/Metal)',
          variant: LiteRtLmModels.gemma4E4bIt.generic,
          modelType: ModelType.gemma4,
          licenseLabel: 'Apache 2.0',
        ),
      ];
}

/// Installable EmbeddingGemma 2 LiteRT-LM profile for multimodal photo search & RAG.
class EmbedderProfile {
  const EmbedderProfile({
    required this.id,
    required this.title,
    required this.approxSizeLabel,
    required this.variant,
    this.supportsImage = false,
    this.supportsAudio = false,
  });

  final String id;
  final String title;
  final String approxSizeLabel;
  final LiteRtEmbedderVariant variant;
  final bool supportsImage;
  final bool supportsAudio;

  static List<EmbedderProfile> get defaults => [
        EmbedderProfile(
          id: 'embeddinggemma-2-text-270m',
          title: 'EmbeddingGemma 2 Text 270M',
          approxSizeLabel: '165 MB',
          variant: LiteRtEmbedders.embeddinggemma2Text270m.generic,
        ),
        EmbedderProfile(
          id: 'embeddinggemma-2-vision-440m',
          title: 'EmbeddingGemma 2 Text + Vision 440M',
          approxSizeLabel: '388 MB',
          variant: LiteRtEmbedders.embeddinggemma2TextVision440m.generic,
          supportsImage: true,
        ),
        EmbedderProfile(
          id: 'embeddinggemma-2-full-740m',
          title: 'EmbeddingGemma 2 Full 740M',
          approxSizeLabel: '485 MB',
          variant: LiteRtEmbedders.embeddinggemma2_740m.generic,
          supportsImage: true,
          supportsAudio: true,
        ),
      ];
}
