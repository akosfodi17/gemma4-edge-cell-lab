import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:flutter/foundation.dart';
import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_edge_ai_litertlm/flutter_edge_ai_litertlm.dart';
import 'package:flutter_edge_lab/core/models/edge_model_config.dart';

/// Central lifecycle controller for on-device Gemma 4 + EmbeddingGemma 2 via `flutter_edge_ai_litertlm`.
class EdgeAiService extends ChangeNotifier {
  bool _initialized = false;
  bool _isDownloadingModel = false;
  bool _isDownloadingEmbedder = false;
  bool _isLoadingModel = false;
  bool _isLoadingEmbedder = false;
  int _modelDownloadPercent = 0;
  int _embedderDownloadPercent = 0;
  String? _lastError;
  String? _statusMessage;

  static const String _envHfToken = String.fromEnvironment('HUGGINGFACE_TOKEN');

  EdgeRuntimeSettings _settings = const EdgeRuntimeSettings();
  InferenceModel? _activeModel;
  EmbeddingModel? _activeEmbedder;
  StorageStats? _storageStats;
  String? _runtimeHfToken;

  bool get initialized => _initialized;
  bool get isDownloadingModel => _isDownloadingModel;
  bool get isDownloadingEmbedder => _isDownloadingEmbedder;
  bool get isLoadingModel => _isLoadingModel;
  bool get isLoadingEmbedder => _isLoadingEmbedder;
  int get modelDownloadPercent => _modelDownloadPercent;
  int get embedderDownloadPercent => _embedderDownloadPercent;
  String? get lastError => _lastError;
  String? get statusMessage => _statusMessage;

  EdgeRuntimeSettings get settings => _settings;
  InferenceModel? get activeModel => _activeModel;
  EmbeddingModel? get activeEmbedder => _activeEmbedder;
  InferenceModelSpec? get activeModelSpec =>
      _initialized ? FlutterEdgeAi.activeModelSpec : null;
  EmbeddingModelSpec? get activeEmbedderSpec =>
      _initialized ? FlutterEdgeAi.activeEmbedderSpec : null;
  StorageStats? get storageStats => _storageStats;

  bool get hasLoadedModel => _activeModel != null && !(_activeModel?.isClosed ?? true);
  bool get hasLoadedEmbedder => _activeEmbedder != null;
  bool get hasConfiguredHfToken =>
      (_runtimeHfToken != null && _runtimeHfToken!.trim().isNotEmpty) ||
      _envHfToken.trim().isNotEmpty;

  /// True when the currently active LiteRT-LM model is a MedGemma 2 checkpoint.
  bool get isMedicalModelActive {
    final name = activeModelSpec?.name.toLowerCase() ?? '';
    return name.contains('medgemma');
  }

  /// Friendly display name for UI headers and chat badges.
  String get activeModelDisplayName =>
      isMedicalModelActive ? 'MedGemma 2 E4B' : 'Gemma 4';

  void setHuggingFaceToken(String? token) {
    final trimmed = token?.trim();
    _runtimeHfToken = (trimmed == null || trimmed.isEmpty) ? null : trimmed;
    notifyListeners();
  }

  String? _resolveHfToken(String? override) {
    final direct = override?.trim();
    if (direct != null && direct.isNotEmpty) return direct;
    if (_runtimeHfToken != null && _runtimeHfToken!.isNotEmpty) return _runtimeHfToken;
    if (_envHfToken.trim().isNotEmpty) return _envHfToken.trim();
    return null;
  }

  Future<void> initialize() async {
    if (_initialized) return;
    try {
      await FlutterEdgeAi.initialize(
        inferenceEngines: const [LiteRtLmEngine()],
        embeddingBackends: const [LiteRtEmbeddingBackend()],
        webStorageMode: WebStorageMode.streaming,
        huggingFaceToken: _envHfToken.trim().isEmpty ? null : _envHfToken.trim(),
      );
      _initialized = true;
      _statusMessage =
          'LiteRT-LM motor regisztrálva (MedGemma 2 E4B, Gemma 4 és EmbeddingGemma 2 készen áll).';
      await refreshStorageStats();
    } catch (e) {
      _lastError = 'Inicializálási hiba: $e';
    }
    notifyListeners();
  }

  Future<void> refreshStorageStats() async {
    if (!_initialized) return;
    try {
      _storageStats = await FlutterEdgeAi.getStorageInfo();
      notifyListeners();
    } catch (_) {
      // Non-fatal in test/web sandboxes
    }
  }

  void updateSettings(EdgeRuntimeSettings next) {
    _settings = next;
    notifyListeners();
  }

  Future<void> installCatalogModel(EdgeModelProfile profile, {String? hfToken}) async {
    await initialize();
    final effectiveToken = _resolveHfToken(hfToken);
    if (profile.requiresHfToken && effectiveToken == null) {
      _lastError =
          '${profile.title} letöltéséhez Hugging Face Read token szükséges '
          '(előtte fogadd el a HAI-DEF feltételeket a ${profile.hfRepo} oldalon), '
          'vagy töltsd be a letöltött .litertlm fájlt a "Helyi .litertlm fájl" gombbal.';
      notifyListeners();
      return;
    }

    _isDownloadingModel = true;
    _modelDownloadPercent = 0;
    _lastError = null;
    _statusMessage = '${profile.title} letöltése...';
    notifyListeners();

    try {
      if (profile.variant != null) {
        await FlutterEdgeAi.installModelFromCatalog(profile.variant!)
            .withProgress((percent) {
          _modelDownloadPercent = percent;
          notifyListeners();
        }).install();
      } else {
        await FlutterEdgeAi.installModel(
          modelType: profile.modelType,
          fileType: ModelFileType.litertlm,
        )
            .fromHuggingFace(
              profile.hfRepo!,
              file: profile.hfFile,
              token: effectiveToken,
            )
            .withProgress((percent) {
          _modelDownloadPercent = percent;
          notifyListeners();
        }).install();
      }
      _statusMessage = '${profile.title} sikeresen telepítve!';
      await refreshStorageStats();
    } catch (e) {
      _lastError = 'Modell telepítési hiba: $e';
    } finally {
      _isDownloadingModel = false;
      notifyListeners();
    }
  }

  Future<void> installLocalLiteRtFile(String filePath) async {
    await initialize();
    _isDownloadingModel = true;
    _lastError = null;
    _statusMessage = 'Helyi .litertlm fájl regisztrálása...';
    notifyListeners();

    try {
      String bundleSummary = '';
      if (!kIsWeb) {
        try {
          final info = await readLiteRtLmBundleInfo(filePath);
          bundleSummary = ' (${info.sections.length} szekció felismerve)';
        } catch (_) {
          // Proceed even if bundle metadata inspection is skipped
        }
      }

      await FlutterEdgeAi.installModel(
        modelType: ModelType.gemma4,
        fileType: ModelFileType.litertlm,
      ).fromFile(filePath).install();

      _statusMessage = 'Helyi modell aktív$bundleSummary!';
      await refreshStorageStats();
    } catch (e) {
      _lastError = 'Helyi modell betöltési hiba: $e';
    } finally {
      _isDownloadingModel = false;
      notifyListeners();
    }
  }

  Future<InferenceModel?> loadActiveModel() async {
    await initialize();
    _isLoadingModel = true;
    _lastError = null;
    final label = activeModelDisplayName;
    _statusMessage = '$label motor betöltése (${_settings.preferredBackend.name})...';
    notifyListeners();

    try {
      // Gemma 4 & MedGemma 2 optimal modality order: images -> text -> audio
      final model = await FlutterEdgeAi.getActiveModel(
        maxTokens: _settings.maxTokens,
        preferredBackend: _settings.preferredBackend,
        supportImage: _settings.supportImage,
        supportAudio: _settings.supportAudio,
        multimodalOrder: MultimodalOrder.imagesTextAudio,
      );
      _activeModel = model;
      _statusMessage = '$label betöltve (kontextus: ${_settings.maxTokens} token, '
          'backend: ${_settings.preferredBackend.name}).';
      return model;
    } catch (e) {
      _lastError = 'Modell betöltési hiba: $e';
      return null;
    } finally {
      _isLoadingModel = false;
      notifyListeners();
    }
  }

  Future<void> closeActiveModel() async {
    final m = _activeModel;
    _activeModel = null;
    if (m != null && !m.isClosed) {
      await m.close();
    }
    _statusMessage = 'Aktív modell lezárva (memória felszabadítva).';
    notifyListeners();
  }

  Future<void> installCatalogEmbedder(EmbedderProfile profile) async {
    await initialize();
    _isDownloadingEmbedder = true;
    _embedderDownloadPercent = 0;
    _lastError = null;
    _statusMessage = '${profile.title} letöltése...';
    notifyListeners();

    try {
      await FlutterEdgeAi.installEmbedder()
          .fromCatalog(profile.variant)
          .withModelProgress((percent) {
        _embedderDownloadPercent = percent;
        notifyListeners();
      }).install();
      _statusMessage = '${profile.title} telepítve!';
      await refreshStorageStats();
    } catch (e) {
      _lastError = 'Embedder telepítési hiba: $e';
    } finally {
      _isDownloadingEmbedder = false;
      notifyListeners();
    }
  }

  Future<EmbeddingModel?> loadActiveEmbedder({
    bool supportImage = true,
    bool supportAudio = false,
  }) async {
    await initialize();
    _isLoadingEmbedder = true;
    _lastError = null;
    notifyListeners();

    try {
      final emb = await FlutterEdgeAi.getActiveEmbedder(
        supportImage: supportImage,
        supportAudio: supportAudio,
      );
      _activeEmbedder = emb;
      _statusMessage = 'EmbeddingGemma 2 betöltve (dim=${emb.dimension}).';
      return emb;
    } catch (e) {
      _lastError = 'Embedder betöltési hiba: $e';
      return null;
    } finally {
      _isLoadingEmbedder = false;
      notifyListeners();
    }
  }

  Future<int> cleanupOrphans() async {
    if (!_initialized) return 0;
    final removed = await FlutterEdgeAi.cleanupStorage();
    await refreshStorageStats();
    _statusMessage = '$removed árva fájl törölve a gyorsítótárból.';
    notifyListeners();
    return removed;
  }

  /// EXIF-upright and <= 1024px PNG downscaler per flutter_edge_ai_litertlm best practices.
  static Future<Uint8List> uprightAndSmallPng(Uint8List rawImage) async {
    final codec = await ui.instantiateImageCodecWithSize(
      await ui.ImmutableBuffer.fromUint8List(rawImage),
      getTargetSize: (w, h) => math.max(w, h) <= 1024
          ? const ui.TargetImageSize()
          : w >= h
              ? const ui.TargetImageSize(width: 1024)
              : const ui.TargetImageSize(height: 1024),
    );
    final frame = await codec.getNextFrame();
    final image = frame.image;
    final png = await image.toByteData(format: ui.ImageByteFormat.png);
    image.dispose();
    codec.dispose();
    return png!.buffer.asUint8List();
  }

  static double cosineSimilarity(List<double> a, List<double> b) {
    final len = math.min(a.length, b.length);
    if (len == 0) return 0.0;
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (var i = 0; i < len; i++) {
      dot += a[i] * b[i];
      na += a[i] * a[i];
      nb += b[i] * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (math.sqrt(na) * math.sqrt(nb));
  }

  @override
  void dispose() {
    _activeModel?.close();
    super.dispose();
  }
}
