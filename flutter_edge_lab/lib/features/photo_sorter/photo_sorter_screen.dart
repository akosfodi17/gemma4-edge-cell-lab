import 'dart:io';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_edge_lab/core/services/agent_tool_router.dart';
import 'package:flutter_edge_lab/core/services/edge_ai_service.dart';
import 'package:path/path.dart' as p;

class _PhotoItem {
  _PhotoItem({
    required this.name,
    required this.bytes,
    this.sourcePath,
  });

  final String name;
  final Uint8List bytes;
  final String? sourcePath;
  String? album;
  List<String> tags = [];
  String? caption;
  String? confidence;
  List<double>? embedding;
  double? similarity;
}

/// Inspired by the FlutterDev Gemma 4 LiteRT-LM demo:
/// 1) Sort photos into albums via native Vision + Tool Calling
/// 2) Search photos semantically via EmbeddingGemma 2 Vision (440M / 740M)
class PhotoSorterScreen extends StatefulWidget {
  const PhotoSorterScreen({
    super.key,
    required this.edgeAi,
  });

  final EdgeAiService edgeAi;

  @override
  State<PhotoSorterScreen> createState() => _PhotoSorterScreenState();
}

class _PhotoSorterScreenState extends State<PhotoSorterScreen> {
  final List<_PhotoItem> _photos = [];
  final TextEditingController _searchCtrl = TextEditingController();
  bool _sorting = false;
  bool _embedding = false;
  String _status = 'Válassz fotókat a lokális rendezéshez vagy szemantikus kereséshez.';

  @override
  void dispose() {
    _searchCtrl.dispose();
    super.dispose();
  }

  Future<void> _pickPhotos() async {
    final files = await FilePicker.pickFiles(type: FileType.image);
    if (files.isEmpty) return;
    final loaded = <_PhotoItem>[];
    for (final f in files) {
      final bytes = await f.readAsBytes();
      final norm = await EdgeAiService.uprightAndSmallPng(bytes);
      loaded.add(_PhotoItem(name: f.name, bytes: norm, sourcePath: f.path));
    }
    setState(() {
      _photos.addAll(loaded);
      _status = '${_photos.length} fotó betöltve (EXIF normalizált, max 1024px).';
    });
  }

  Future<void> _sortWithGemma4Tools() async {
    if (_photos.isEmpty || _sorting) return;
    final model = widget.edgeAi.activeModel ?? await widget.edgeAi.loadActiveModel();
    if (model == null) {
      setState(() => _status = 'Először töltsd be a Gemma 4 modellt a Modell Központban!');
      return;
    }

    setState(() {
      _sorting = true;
      _status = 'Gemma 4 Vision + Tool Calling fotórendezés fut...';
    });

    try {
      for (var i = 0; i < _photos.length; i++) {
        final item = _photos[i];
        setState(() => _status = 'Feldolgozás (${i + 1}/${_photos.length}): ${item.name}...');
        final chat = await model.openChat(
          tools: AgentToolRouter.photoSorterTools,
          supportsFunctionCalls: true,
          supportImage: true,
          modelType: ModelType.gemma4,
          systemInstruction:
              'You are a local photo organizer. For every photo, ALWAYS invoke classify_and_plan_photo '
              'with an album name, 3-5 tags, and a concise caption.',
        );
        try {
          await chat.addQueryChunk(Message.withImages(
            text: 'Classify this photo and call classify_and_plan_photo.',
            imageBytes: [item.bytes],
            isUser: true,
          ));

          final stream = chat.generateChatResponseWithTools(
            maxToolTurns: 2,
            onToolCall: (call) async {
              if (call.name == 'classify_and_plan_photo') {
                item.album = (call.args['album'] as String?) ?? 'Other';
                final rawTags = call.args['tags'];
                item.tags = rawTags is List
                    ? rawTags.map((e) => e.toString()).toList()
                    : <String>[];
                item.caption = call.args['caption'] as String?;
                item.confidence = (call.args['confidence'] as String?) ?? 'medium';
              }
              return {'status': 'recorded', 'album': item.album};
            },
          );
          await for (final _ in stream) {
            // Drain stream until final turn completes
          }
          item.album ??= 'Uncategorized';
        } finally {
          await chat.close();
        }
        if (mounted) setState(() {});
      }
      setState(() => _status = 'Kész! ${_photos.length} fotó besorolva (még nem mozgattuk a fájlokat).');
    } catch (e) {
      setState(() => _status = 'Hiba a rendezés során: $e');
    } finally {
      if (mounted) setState(() => _sorting = false);
    }
  }

  Future<void> _exportSortedFolders() async {
    if (kIsWeb) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Mappába rendezés asztali/mobil platformon érhető el.')),
      );
      return;
    }
    final outUri = await FilePicker.pickDirectory(
      dialogTitle: 'Válassz célmappát a rendezett albumokhoz (másolás)',
    );
    if (outUri == null || outUri.scheme != 'file') return;
    final outDir = outUri.toFilePath();

    var copied = 0;
    for (final item in _photos) {
      final safeAlbum = (item.album ?? 'Uncategorized')
          .replaceAll(RegExp(r'[^a-zA-Z0-9_\- ]'), '_')
          .trim();
      final albumDir = Directory(p.join(outDir, safeAlbum.isEmpty ? 'Other' : safeAlbum));
      await albumDir.create(recursive: true);
      final dest = File(p.join(albumDir.path, item.name));
      if (item.sourcePath != null && await File(item.sourcePath!).exists()) {
        await File(item.sourcePath!).copy(dest.path);
      } else {
        await dest.writeAsBytes(item.bytes);
      }
      copied++;
    }
    if (!mounted) return;
    setState(() => _status = '$copied fotó sikeresen lemásolva albumokba: $outDir');
  }

  Future<void> _semanticSearch() async {
    final query = _searchCtrl.text.trim();
    if (query.isEmpty || _photos.isEmpty || _embedding) return;
    final emb = widget.edgeAi.activeEmbedder ??
        await widget.edgeAi.loadActiveEmbedder(supportImage: true);
    if (emb == null) {
      setState(() => _status = 'Telepítsd az EmbeddingGemma 2 (440M vagy 740M) modellt a Modell Központban!');
      return;
    }

    setState(() {
      _embedding = true;
      _status = 'EmbeddingGemma 2 Vision vektorok számítása...';
    });

    try {
      for (final item in _photos) {
        item.embedding ??= await emb.embed(
          EmbeddingInput.image(item.bytes),
          taskType: TaskType.retrievalDocument,
        );
      }
      final qVec = await emb.embed(
        EmbeddingInput.text(query),
        taskType: TaskType.none, // Best practice for text-over-image search
      );
      for (final item in _photos) {
        item.similarity = EdgeAiService.cosineSimilarity(qVec, item.embedding!);
      }
      _photos.sort((a, b) => (b.similarity ?? -1).compareTo(a.similarity ?? -1));
      setState(() => _status = 'Szemantikus találatok rangsorolva erre: "$query"');
    } catch (e) {
      setState(() => _status = 'Keresési hiba: $e');
    } finally {
      if (mounted) setState(() => _embedding = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.all(20),
          child: Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text('Okos Fotórendező (Gemma 4 Tool Calling + EmbeddingGemma 2 Vision)',
                      style: Theme.of(context).textTheme.titleMedium),
                  const SizedBox(height: 6),
                  Text(_status, style: TextStyle(color: cs.secondary, fontSize: 13)),
                  const SizedBox(height: 12),
                  Wrap(
                    spacing: 10,
                    runSpacing: 10,
                    children: [
                      FilledButton.tonalIcon(
                        onPressed: _pickPhotos,
                        icon: const Icon(Icons.photo_library_outlined),
                        label: const Text('Fotók kiválasztása'),
                      ),
                      FilledButton.icon(
                        onPressed: _photos.isEmpty || _sorting ? null : _sortWithGemma4Tools,
                        icon: const Icon(Icons.auto_fix_high),
                        label: const Text('Rendezés Gemma 4 Tool Callinggal'),
                      ),
                      OutlinedButton.icon(
                        onPressed: _photos.any((e) => e.album != null) ? _exportSortedFolders : null,
                        icon: const Icon(Icons.drive_file_move_outlined),
                        label: const Text('Albumok mentése mappákba'),
                      ),
                      if (_photos.isNotEmpty)
                        TextButton(
                          onPressed: () => setState(() => _photos.clear()),
                          child: const Text('Lista ürítése'),
                        ),
                    ],
                  ),
                  const SizedBox(height: 12),
                  Row(
                    children: [
                      Expanded(
                        child: TextField(
                          controller: _searchCtrl,
                          onSubmitted: (_) => _semanticSearch(),
                          decoration: const InputDecoration(
                            hintText: 'Szemantikus képkeresés EmbeddingGemma 2-vel (pl. "piros bicikli" vagy "mikroszkóp")',
                            prefixIcon: Icon(Icons.image_search),
                          ),
                        ),
                      ),
                      const SizedBox(width: 10),
                      FilledButton.tonal(
                        onPressed: _photos.isEmpty || _embedding ? null : _semanticSearch,
                        child: const Text('Keresés'),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ),
        Expanded(
          child: _photos.isEmpty
              ? const Center(
                  child: Text('Válassz ki fotókat a Gemma 4 Vision + Tool Calling kipróbálásához!',
                      style: TextStyle(color: Colors.white54)),
                )
              : GridView.builder(
                  padding: const EdgeInsets.fromLTRB(20, 0, 20, 20),
                  gridDelegate: const SliverGridDelegateWithMaxCrossAxisExtent(
                    maxCrossAxisExtent: 310,
                    mainAxisSpacing: 14,
                    crossAxisSpacing: 14,
                    childAspectRatio: 0.82,
                  ),
                  itemCount: _photos.length,
                  itemBuilder: (context, idx) {
                    final item = _photos[idx];
                    return Card(
                      clipBehavior: Clip.antiAlias,
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Expanded(
                            child: Stack(
                              fit: StackFit.expand,
                              children: [
                                Image.memory(item.bytes, fit: BoxFit.cover),
                                if (item.album != null)
                                  Positioned(
                                    top: 8,
                                    left: 8,
                                    child: Chip(
                                      label: Text(item.album!,
                                          style: const TextStyle(fontWeight: FontWeight.bold)),
                                      backgroundColor: const Color(0xCC0A0F1E),
                                    ),
                                  ),
                                if (item.similarity != null)
                                  Positioned(
                                    top: 8,
                                    right: 8,
                                    child: Chip(
                                      label: Text('cos ${item.similarity!.toStringAsFixed(2)}'),
                                      backgroundColor: const Color(0xCC0A0F1E),
                                    ),
                                  ),
                              ],
                            ),
                          ),
                          Padding(
                            padding: const EdgeInsets.all(10),
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(item.name,
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: const TextStyle(fontWeight: FontWeight.w600)),
                                if (item.caption != null) ...[
                                  const SizedBox(height: 4),
                                  Text(item.caption!,
                                      maxLines: 2,
                                      overflow: TextOverflow.ellipsis,
                                      style: const TextStyle(fontSize: 12, color: Colors.white70)),
                                ],
                                if (item.tags.isNotEmpty) ...[
                                  const SizedBox(height: 6),
                                  Wrap(
                                    spacing: 4,
                                    runSpacing: 4,
                                    children: item.tags
                                        .take(4)
                                        .map((t) => Text('#$t',
                                            style: TextStyle(fontSize: 11, color: cs.primary)))
                                        .toList(),
                                  ),
                                ],
                              ],
                            ),
                          ),
                        ],
                      ),
                    );
                  },
                ),
        ),
      ],
    );
  }
}
