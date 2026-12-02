import 'dart:async';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_edge_lab/core/services/commentary_bridge.dart';
import 'package:flutter_edge_lab/core/services/edge_ai_service.dart';

class _CommentaryEntry {
  const _CommentaryEntry({
    required this.timestamp,
    required this.frameName,
    required this.text,
    required this.mood,
    required this.sentToBridge,
  });

  final DateTime timestamp;
  final String frameName;
  final String text;
  final String mood;
  final bool sentToBridge;
}

/// Inspired by the FlutterDev Gemma 4 LiteRT-LM demo:
/// Live visual game / frame commentary + optional Voice/TTS & Reachy Mini robot reaction bridge!
class LiveCommentatorScreen extends StatefulWidget {
  const LiveCommentatorScreen({
    super.key,
    required this.edgeAi,
    required this.commentaryBridge,
  });

  final EdgeAiService edgeAi;
  final CommentaryBridgeClient commentaryBridge;

  @override
  State<LiveCommentatorScreen> createState() => _LiveCommentatorScreenState();
}

class _LiveCommentatorScreenState extends State<LiveCommentatorScreen> {
  final List<({String name, Uint8List bytes})> _frames = [];
  final List<_CommentaryEntry> _feed = [];
  String _persona = 'E-sport Hype (Magyar)';
  String _mood = 'excited';
  int _intervalSeconds = 4;
  bool _forwardToBridge = true;
  bool _running = false;
  int _frameIndex = 0;
  String _liveStreamingText = '';
  Timer? _timer;
  bool _busyTick = false;

  static const _personas = <String, String>{
    'E-sport Hype (Magyar)':
        'Te egy energikus magyar e-sport kommentátor vagy. 1-2 pörgős mondatban kommentáld élőben, mi történik a képen!',
    'Taktikai Elemző':
        'Te egy profi taktikai elemző vagy. 2 tömör mondatban mondd el a legfontosabb helyzetet és a legjobb következő lépést.',
    'Reachy Mini Robot Társ':
        'Te Reachy Mini vagy, egy lelkes, vicces kis asztali robot. 1-2 szórakoztató mondatban reagálj arra, amit látsz!',
    'English Play-by-Play':
        'You are an electrifying esports live commentator. Give a punchy 1-2 sentence live call of the action shown in this frame.',
  };

  @override
  void dispose() {
    _timer?.cancel();
    super.dispose();
  }

  Future<void> _pickFrames() async {
    final files = await FilePicker.pickFiles(type: FileType.image);
    if (files.isEmpty) return;
    final items = <({String name, Uint8List bytes})>[];
    for (final f in files) {
      final bytes = await f.readAsBytes();
      final norm = await EdgeAiService.uprightAndSmallPng(bytes);
      items.add((name: f.name, bytes: norm));
    }
    setState(() {
      _frames
        ..clear()
        ..addAll(items);
      _frameIndex = 0;
    });
  }

  Future<void> _commentOnFrame(int idx) async {
    if (_busyTick || idx >= _frames.length) return;
    final model = widget.edgeAi.activeModel ?? await widget.edgeAi.loadActiveModel();
    if (model == null) {
      _stopLoop();
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Töltsd be a Gemma 4 modellt a Modell Központban!')),
      );
      return;
    }

    _busyTick = true;
    final frame = _frames[idx];
    setState(() => _liveStreamingText = '');

    final chat = await model.openChat(
      supportImage: true,
      enableThinking: false, // Low-latency live commentary!
      modelType: ModelType.gemma4,
      maxOutputTokens: 120,
      systemInstruction: _personas[_persona],
    );

    final buf = StringBuffer();
    try {
      await chat.addQueryChunk(Message.withImages(
        text: 'Kommentáld ezt a képkockát élőben!',
        imageBytes: [frame.bytes],
        isUser: true,
      ));
      await for (final resp in chat.generateChatResponseAsync()) {
        if (resp is TextResponse) {
          buf.write(resp.token);
          if (mounted) setState(() => _liveStreamingText = buf.toString());
        }
      }
      final finalText = buf.toString().trim();
      var bridged = false;
      if (_forwardToBridge && finalText.isNotEmpty) {
        try {
          await widget.commentaryBridge.sendCommentary(
            text: finalText,
            mood: _mood,
            speak: true,
          );
          bridged = true;
        } catch (_) {
          bridged = false;
        }
      }
      if (mounted && finalText.isNotEmpty) {
        setState(() {
          _feed.insert(
            0,
            _CommentaryEntry(
              timestamp: DateTime.now(),
              frameName: frame.name,
              text: finalText,
              mood: _mood,
              sentToBridge: bridged,
            ),
          );
          _liveStreamingText = '';
        });
      }
    } catch (e) {
      if (mounted) setState(() => _liveStreamingText = '[Hiba: $e]');
    } finally {
      await chat.close();
      _busyTick = false;
    }
  }

  void _startLoop() {
    if (_frames.isEmpty) return;
    setState(() => _running = true);
    _commentOnFrame(_frameIndex);
    _timer?.cancel();
    _timer = Timer.periodic(Duration(seconds: _intervalSeconds), (_) {
      if (!_running || _busyTick) return;
      _frameIndex = (_frameIndex + 1) % _frames.length;
      _commentOnFrame(_frameIndex);
    });
  }

  void _stopLoop() {
    _timer?.cancel();
    setState(() => _running = false);
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    final activeFrame = _frames.isNotEmpty ? _frames[_frameIndex % _frames.length] : null;

    return Padding(
      padding: const EdgeInsets.all(20),
      child: Column(
        children: [
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text('Élő Kép / Játék Kommentátor + Reachy Mini / TTS Híd',
                      style: Theme.of(context).textTheme.titleMedium),
                  const SizedBox(height: 10),
                  Wrap(
                    spacing: 12,
                    runSpacing: 10,
                    crossAxisAlignment: WrapCrossAlignment.center,
                    children: [
                      FilledButton.tonalIcon(
                        onPressed: _pickFrames,
                        icon: const Icon(Icons.video_library_outlined),
                        label: Text(_frames.isEmpty
                            ? 'Képkockák / Játék screenshotok kiválasztása'
                            : '${_frames.length} képkocka betöltve'),
                      ),
                      DropdownMenu<String>(
                        label: const Text('Stílus'),
                        initialSelection: _persona,
                        dropdownMenuEntries: _personas.keys
                            .map((k) => DropdownMenuEntry(value: k, label: k))
                            .toList(),
                        onSelected: (v) {
                          if (v != null) setState(() => _persona = v);
                        },
                      ),
                      DropdownMenu<String>(
                        label: const Text('Reachy hangulat'),
                        initialSelection: _mood,
                        dropdownMenuEntries: const [
                          DropdownMenuEntry(value: 'excited', label: 'Excited (Lelkes)'),
                          DropdownMenuEntry(value: 'surprised', label: 'Surprised (Meglepett)'),
                          DropdownMenuEntry(value: 'analytical', label: 'Analytical (Elemző)'),
                          DropdownMenuEntry(value: 'calm', label: 'Calm (Nyugodt)'),
                        ],
                        onSelected: (v) {
                          if (v != null) setState(() => _mood = v);
                        },
                      ),
                      DropdownMenu<int>(
                        label: const Text('Időköz'),
                        initialSelection: _intervalSeconds,
                        dropdownMenuEntries: const [
                          DropdownMenuEntry(value: 3, label: '3 mp'),
                          DropdownMenuEntry(value: 5, label: '5 mp'),
                          DropdownMenuEntry(value: 10, label: '10 mp'),
                        ],
                        onSelected: (v) {
                          if (v != null) setState(() => _intervalSeconds = v);
                        },
                      ),
                      FilterChip(
                        label: const Text('Küldés TTS / Reachy Bridge-re'),
                        selected: _forwardToBridge,
                        onSelected: (v) => setState(() => _forwardToBridge = v),
                      ),
                      if (!_running)
                        FilledButton.icon(
                          onPressed: _frames.isEmpty ? null : _startLoop,
                          icon: const Icon(Icons.play_arrow),
                          label: const Text('Élő kommentár indítása'),
                        )
                      else
                        FilledButton.tonalIcon(
                          onPressed: _stopLoop,
                          icon: const Icon(Icons.stop),
                          label: const Text('Leállítás'),
                        ),
                    ],
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 16),
          Expanded(
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Expanded(
                  flex: 5,
                  child: Card(
                    clipBehavior: Clip.antiAlias,
                    child: activeFrame == null
                        ? const Center(
                            child: Padding(
                              padding: EdgeInsets.all(24),
                              child: Text(
                                'Válassz ki játék- vagy kamera-képkockákat, majd indítsd el az élő Gemma 4 Vision kommentárt!',
                                textAlign: TextAlign.center,
                                style: TextStyle(color: Colors.white54),
                              ),
                            ),
                          )
                        : Column(
                            children: [
                              Expanded(
                                child: Image.memory(activeFrame.bytes, fit: BoxFit.contain),
                              ),
                              if (_liveStreamingText.isNotEmpty)
                                Container(
                                  width: double.infinity,
                                  padding: const EdgeInsets.all(14),
                                  color: cs.primary.withValues(alpha: 0.14),
                                  child: Text(
                                    '🎙️ $_liveStreamingText',
                                    style: const TextStyle(fontWeight: FontWeight.w600),
                                  ),
                                ),
                            ],
                          ),
                  ),
                ),
                const SizedBox(width: 16),
                Expanded(
                  flex: 4,
                  child: Card(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Padding(
                          padding: const EdgeInsets.all(14),
                          child: Text('Élő Kommentár Napló',
                              style: Theme.of(context).textTheme.titleSmall),
                        ),
                        const Divider(height: 1),
                        Expanded(
                          child: ListView.builder(
                            padding: const EdgeInsets.all(12),
                            itemCount: _feed.length,
                            itemBuilder: (context, idx) {
                              final item = _feed[idx];
                              return ListTile(
                                dense: true,
                                contentPadding: const EdgeInsets.symmetric(vertical: 4),
                                title: Text(item.text),
                                subtitle: Text(
                                  '${item.frameName} · mood=${item.mood}'
                                  '${item.sentToBridge ? " · 🤖 Reachy/TTS elküldve" : ""}',
                                  style: TextStyle(fontSize: 11, color: cs.secondary),
                                ),
                              );
                            },
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
