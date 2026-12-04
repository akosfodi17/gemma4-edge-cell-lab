import 'package:file_picker/file_picker.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_edge_lab/core/models/cellgemma_models.dart';
import 'package:flutter_edge_lab/core/models/edge_model_config.dart';
import 'package:flutter_edge_lab/core/services/cellgemma_client.dart';
import 'package:flutter_edge_lab/core/services/commentary_bridge.dart';
import 'package:flutter_edge_lab/core/services/edge_ai_service.dart';

class ModelHubScreen extends StatefulWidget {
  const ModelHubScreen({
    super.key,
    required this.edgeAi,
    required this.cellGemma,
    required this.commentaryBridge,
  });

  final EdgeAiService edgeAi;
  final CellGemmaClient cellGemma;
  final CommentaryBridgeClient commentaryBridge;

  @override
  State<ModelHubScreen> createState() => _ModelHubScreenState();
}

class _ModelHubScreenState extends State<ModelHubScreen> {
  late final TextEditingController _cellUrlCtrl;
  late final TextEditingController _bridgeUrlCtrl;
  final TextEditingController _hfTokenCtrl = TextEditingController();
  CellGemmaHealth? _cellHealth;
  bool? _bridgeOnline;
  bool _checkingServices = false;
  bool _obscureHfToken = true;

  @override
  void initState() {
    super.initState();
    _cellUrlCtrl = TextEditingController(text: widget.cellGemma.baseUrl);
    _bridgeUrlCtrl = TextEditingController(text: widget.commentaryBridge.baseUrl);
    _probeServices();
  }

  @override
  void dispose() {
    _cellUrlCtrl.dispose();
    _bridgeUrlCtrl.dispose();
    _hfTokenCtrl.dispose();
    super.dispose();
  }

  Future<void> _probeServices() async {
    setState(() => _checkingServices = true);
    widget.cellGemma.setBaseUrl(_cellUrlCtrl.text);
    widget.commentaryBridge.setBaseUrl(_bridgeUrlCtrl.text);
    final health = await widget.cellGemma.checkHealth();
    final bridgeOk = await widget.commentaryBridge.checkOnline();
    if (!mounted) return;
    setState(() {
      _cellHealth = health;
      _bridgeOnline = bridgeOk;
      _checkingServices = false;
    });
  }

  Future<void> _pickLocalModel() async {
    if (kIsWeb) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Weben a katalógusból telepíts .litertlm modellt.')),
      );
      return;
    }
    final files = await FilePicker.pickFiles(
      dialogTitle: 'Válassz egy helyi .litertlm modellt',
      type: FileType.custom,
      allowedExtensions: ['litertlm'],
    );
    final path = files.isEmpty ? null : files.first.path;
    if (path != null) {
      await widget.edgeAi.installLocalLiteRtFile(path);
    }
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    return ListenableBuilder(
      listenable: widget.edgeAi,
      builder: (context, _) {
        final ai = widget.edgeAi;
        final settings = ai.settings;

        return ListView(
          padding: const EdgeInsets.all(20),
          children: [
            _HeaderBanner(
              title: 'MedGemma 2, Gemma 4 & CellGemma Lokális Vezérlőközpont',
              subtitle:
                  'Telepítsd és futtasd a MedGemma 2 E4B, Gemma 4 (.litertlm) és EmbeddingGemma 2 modelleket 100%-ban offline, és csatlakozz a lokális CellGemma-E4B laborhoz.',
              statusText: ai.hasLoadedModel
                  ? '${ai.activeModelDisplayName} Aktív (${settings.preferredBackend.name.toUpperCase()})'
                  : 'Nincs betöltött LLM',
              statusOk: ai.hasLoadedModel,
            ),
            const SizedBox(height: 16),

            if (ai.statusMessage != null || ai.lastError != null) ...[
              Card(
                color: ai.lastError != null
                    ? cs.error.withValues(alpha: 0.14)
                    : cs.primary.withValues(alpha: 0.10),
                child: Padding(
                  padding: const EdgeInsets.all(14),
                  child: Row(
                    children: [
                      Icon(
                        ai.lastError != null ? Icons.error_outline : Icons.info_outline,
                        color: ai.lastError != null ? cs.error : cs.primary,
                      ),
                      const SizedBox(width: 12),
                      Expanded(
                        child: Text(ai.lastError ?? ai.statusMessage ?? ''),
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 16),
            ],

            // 1. MedGemma 2 & Gemma 4 LiteRT-LM Model Catalog
            Card(
              child: Padding(
                padding: const EdgeInsets.all(18),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        Expanded(
                          child: Text(
                            '1. MedGemma 2 & Gemma 4 LiteRT-LM Modellek',
                            style: Theme.of(context).textTheme.titleMedium,
                          ),
                        ),
                        const SizedBox(width: 12),
                        OutlinedButton.icon(
                          onPressed: ai.isDownloadingModel ? null : _pickLocalModel,
                          icon: const Icon(Icons.folder_open, size: 18),
                          label: const Text('Helyi .litertlm fájl'),
                        ),
                      ],
                    ),
                    const SizedBox(height: 6),
                    Text(
                      'Aktív telepített modell: ${ai.activeModelSpec?.name ?? "Még nincs telepítve"}',
                      style: TextStyle(color: cs.secondary),
                    ),
                    const SizedBox(height: 12),
                    TextField(
                      controller: _hfTokenCtrl,
                      obscureText: _obscureHfToken,
                      onChanged: ai.setHuggingFaceToken,
                      decoration: InputDecoration(
                        labelText: 'Hugging Face Read Token (csak MedGemma 2 letöltéshez)',
                        hintText: 'hf_... (vagy indítsd --dart-define=HUGGINGFACE_TOKEN=...)',
                        helperText:
                            'A MedGemma 2 E4B letöltéséhez fogadd el a HAI-DEF feltételeket a '
                            'huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm oldalon. '
                            'A sima Gemma 4 modellekhez NEM kell token.',
                        helperMaxLines: 2,
                        prefixIcon: const Icon(Icons.key_outlined),
                        suffixIcon: IconButton(
                          tooltip: _obscureHfToken ? 'Token mutatása' : 'Token elrejtése',
                          onPressed: () => setState(() => _obscureHfToken = !_obscureHfToken),
                          icon: Icon(
                            _obscureHfToken ? Icons.visibility_outlined : Icons.visibility_off_outlined,
                          ),
                        ),
                      ),
                    ),
                    const SizedBox(height: 12),
                    if (ai.isDownloadingModel) ...[
                      LinearProgressIndicator(value: ai.modelDownloadPercent / 100.0),
                      const SizedBox(height: 6),
                      Text('Letöltés: ${ai.modelDownloadPercent}%'),
                      const SizedBox(height: 12),
                    ],
                    for (final profile in EdgeModelProfile.defaults)
                      Container(
                        margin: const EdgeInsets.only(bottom: 10),
                        padding: const EdgeInsets.all(14),
                        decoration: BoxDecoration(
                          color: profile.isMedical
                              ? const Color(0xFF0E1D2F)
                              : const Color(0xFF0D1426),
                          borderRadius: BorderRadius.circular(12),
                          border: Border.all(
                            color: profile.isMedical
                                ? const Color(0xFF2DD4BF).withValues(alpha: 0.55)
                                : const Color(0xFF243154),
                          ),
                        ),
                        child: Row(
                          children: [
                            Expanded(
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Wrap(
                                    spacing: 8,
                                    runSpacing: 4,
                                    crossAxisAlignment: WrapCrossAlignment.center,
                                    children: [
                                      Text(profile.title,
                                          style: const TextStyle(fontWeight: FontWeight.bold)),
                                      Chip(
                                        visualDensity: VisualDensity.compact,
                                        label: Text(
                                          profile.isMedical
                                              ? 'Orvosi · ${profile.licenseLabel}'
                                              : profile.licenseLabel,
                                          style: const TextStyle(fontSize: 11),
                                        ),
                                      ),
                                    ],
                                  ),
                                  const SizedBox(height: 4),
                                  Text(profile.subtitle,
                                      style: const TextStyle(fontSize: 12, color: Colors.white70)),
                                  const SizedBox(height: 4),
                                  Text(
                                    'Méret: ${profile.approxSizeLabel} · Ajánlott: ${profile.recommendedHardware}',
                                    style: TextStyle(fontSize: 11, color: cs.primary),
                                  ),
                                ],
                              ),
                            ),
                            const SizedBox(width: 12),
                            FilledButton.tonalIcon(
                              onPressed: ai.isDownloadingModel
                                  ? null
                                  : () => ai.installCatalogModel(
                                        profile,
                                        hfToken: _hfTokenCtrl.text,
                                      ),
                              icon: const Icon(Icons.download, size: 18),
                              label: const Text('Telepítés'),
                            ),
                          ],
                        ),
                      ),
                    const SizedBox(height: 4),
                    const Text(
                      '⚠️ A MedGemma 2 fejlesztői/kutatási alapmodell (HAI-DEF); önálló klinikai '
                      'diagnózisra vagy kezelési döntésre validálás nélkül nem használható.',
                      style: TextStyle(fontSize: 11, color: Colors.white54),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 16),

            // 2. Runtime Acceleration & Engine Controls
            Card(
              child: Padding(
                padding: const EdgeInsets.all(18),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text('2. Futásidejű gyorsító & Kontextus (LiteRT-LM)',
                        style: Theme.of(context).textTheme.titleMedium),
                    const SizedBox(height: 12),
                    Wrap(
                      spacing: 12,
                      runSpacing: 12,
                      crossAxisAlignment: WrapCrossAlignment.center,
                      children: [
                        SegmentedButton<PreferredBackend>(
                          segments: const [
                            ButtonSegment(
                                value: PreferredBackend.gpu,
                                label: Text('GPU (DX12/Vulkan/Metal)'),
                                icon: Icon(Icons.memory)),
                            ButtonSegment(
                                value: PreferredBackend.cpu,
                                label: Text('CPU (XNNPack)'),
                                icon: Icon(Icons.developer_board)),
                            ButtonSegment(
                                value: PreferredBackend.npu,
                                label: Text('NPU'),
                                icon: Icon(Icons.bolt)),
                          ],
                          selected: {settings.preferredBackend},
                          onSelectionChanged: (sel) =>
                              ai.updateSettings(settings.copyWith(preferredBackend: sel.first)),
                        ),
                        DropdownMenu<int>(
                          label: const Text('maxTokens'),
                          initialSelection: settings.maxTokens,
                          dropdownMenuEntries: const [
                            DropdownMenuEntry(value: 2048, label: '2048 token'),
                            DropdownMenuEntry(value: 4096, label: '4096 token (Ajánlott)'),
                            DropdownMenuEntry(value: 8192, label: '8192 token (16+ GB RAM)'),
                          ],
                          onSelected: (v) {
                            if (v != null) {
                              ai.updateSettings(settings.copyWith(maxTokens: v));
                            }
                          },
                        ),
                      ],
                    ),
                    const SizedBox(height: 10),
                    Wrap(
                      spacing: 16,
                      children: [
                        FilterChip(
                          label: const Text('Vision (Kép bemenet)'),
                          selected: settings.supportImage,
                          onSelected: (v) => ai.updateSettings(settings.copyWith(supportImage: v)),
                        ),
                        FilterChip(
                          label: const Text('Audio (WAV bemenet)'),
                          selected: settings.supportAudio,
                          onSelected: (v) => ai.updateSettings(settings.copyWith(supportAudio: v)),
                        ),
                        FilterChip(
                          label: const Text('Thinking Mode (Gondolkodás)'),
                          selected: settings.enableThinking,
                          onSelected: (v) =>
                              ai.updateSettings(settings.copyWith(enableThinking: v)),
                        ),
                      ],
                    ),
                    const SizedBox(height: 14),
                    Wrap(
                      spacing: 12,
                      children: [
                        FilledButton.icon(
                          onPressed: ai.isLoadingModel ? null : ai.loadActiveModel,
                          icon: ai.isLoadingModel
                              ? const SizedBox(
                                  width: 16,
                                  height: 16,
                                  child: CircularProgressIndicator(strokeWidth: 2),
                                )
                              : const Icon(Icons.play_arrow),
                          label: Text(ai.hasLoadedModel
                              ? 'Motor újratöltése új beállításokkal'
                              : '${ai.activeModelDisplayName} betöltése memóriába'),
                        ),
                        if (ai.hasLoadedModel)
                          OutlinedButton.icon(
                            onPressed: ai.closeActiveModel,
                            icon: const Icon(Icons.stop_circle_outlined),
                            label: const Text('Modell lezárása (RAM felszabadítás)'),
                          ),
                      ],
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 16),

            // 3. EmbeddingGemma 2 (for Multimodal Photo Search & RAG)
            Card(
              child: Padding(
                padding: const EdgeInsets.all(18),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text('3. EmbeddingGemma 2 (.litertlm) — Multimodális Keresés & RAG',
                        style: Theme.of(context).textTheme.titleMedium),
                    const SizedBox(height: 6),
                    Text(
                      'Aktív embedder: ${ai.activeEmbedderSpec?.name ?? "Nincs telepítve"}',
                      style: TextStyle(color: cs.secondary),
                    ),
                    const SizedBox(height: 10),
                    if (ai.isDownloadingEmbedder) ...[
                      LinearProgressIndicator(value: ai.embedderDownloadPercent / 100.0),
                      const SizedBox(height: 6),
                      Text('Embedder letöltés: ${ai.embedderDownloadPercent}%'),
                      const SizedBox(height: 10),
                    ],
                    Wrap(
                      spacing: 10,
                      runSpacing: 10,
                      children: [
                        for (final ep in EmbedderProfile.defaults)
                          ActionChip(
                            avatar: Icon(
                              ep.supportsAudio
                                  ? Icons.graphic_eq
                                  : ep.supportsImage
                                      ? Icons.image_search
                                      : Icons.text_fields,
                              size: 18,
                            ),
                            label: Text('${ep.title} (${ep.approxSizeLabel})'),
                            onPressed: ai.isDownloadingEmbedder
                                ? null
                                : () => ai.installCatalogEmbedder(ep),
                          ),
                      ],
                    ),
                    const SizedBox(height: 12),
                    FilledButton.tonalIcon(
                      onPressed: ai.isLoadingEmbedder
                          ? null
                          : () => ai.loadActiveEmbedder(supportImage: true),
                      icon: const Icon(Icons.hub_outlined),
                      label: Text(ai.hasLoadedEmbedder
                          ? 'Embedder aktív (dim=${ai.activeEmbedder!.dimension})'
                          : 'Aktív EmbeddingGemma 2 betöltése'),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 16),

            // 4. Local Services (CellGemma Lab & Reachy Mini Voice Bridge) + Storage
            Card(
              child: Padding(
                padding: const EdgeInsets.all(18),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        Text('4. Lokális Háttérszolgáltatások (CellGemma & Voice/Reachy)',
                            style: Theme.of(context).textTheme.titleMedium),
                        FilledButton.tonalIcon(
                          onPressed: _checkingServices ? null : _probeServices,
                          icon: const Icon(Icons.refresh, size: 18),
                          label: const Text('Kapcsolat teszt'),
                        ),
                      ],
                    ),
                    const SizedBox(height: 12),
                    Row(
                      children: [
                        Expanded(
                          child: TextField(
                            controller: _cellUrlCtrl,
                            decoration: InputDecoration(
                              labelText: 'CellGemma FastAPI URL',
                              helperText: _cellHealth == null
                                  ? 'Ellenőrzés...'
                                  : _cellHealth!.online
                                      ? 'Online · Backend: ${_cellHealth!.backend} (${_cellHealth!.datasetsAvailable} decoder)'
                                      : 'Offline — indítsd: cellgemma-lab serve',
                            ),
                          ),
                        ),
                        const SizedBox(width: 12),
                        Expanded(
                          child: TextField(
                            controller: _bridgeUrlCtrl,
                            decoration: InputDecoration(
                              labelText: 'Voice / Reachy Mini Bridge URL',
                              helperText: _bridgeOnline == true
                                  ? 'Online · TTS / Reachy Mini aktív'
                                  : 'Opcionális — indítsd: python litert_bridge/voice_robotics_bridge.py --tts',
                            ),
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 16),
                    if (ai.storageStats != null)
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceBetween,
                        children: [
                          Text(
                            'Helyi modell tárhely: ${ai.storageStats!.totalFiles} fájl · '
                            '${(ai.storageStats!.totalSizeBytes / (1024 * 1024)).toStringAsFixed(1)} MB',
                            style: const TextStyle(color: Colors.white70),
                          ),
                          TextButton.icon(
                            onPressed: ai.cleanupOrphans,
                            icon: const Icon(Icons.cleaning_services_outlined, size: 18),
                            label: const Text('Árva fájlok törlése'),
                          ),
                        ],
                      ),
                  ],
                ),
              ),
            ),
          ],
        );
      },
    );
  }
}

class _HeaderBanner extends StatelessWidget {
  const _HeaderBanner({
    required this.title,
    required this.subtitle,
    required this.statusText,
    required this.statusOk,
  });

  final String title;
  final String subtitle;
  final String statusText;
  final bool statusOk;

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    return Container(
      padding: const EdgeInsets.all(20),
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(16),
        gradient: const LinearGradient(
          colors: [Color(0xFF10203E), Color(0xFF132D44)],
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
        ),
        border: Border.all(color: cs.primary.withValues(alpha: 0.35)),
      ),
      child: Row(
        children: [
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(title, style: Theme.of(context).textTheme.titleLarge),
                const SizedBox(height: 6),
                Text(subtitle, style: const TextStyle(color: Colors.white70)),
              ],
            ),
          ),
          const SizedBox(width: 12),
          Chip(
            avatar: Icon(
              statusOk ? Icons.check_circle : Icons.pause_circle_outline,
              color: statusOk ? const Color(0xFF34D399) : Colors.amber,
              size: 18,
            ),
            label: Text(statusText),
          ),
        ],
      ),
    );
  }
}
