import 'dart:convert';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_edge_lab/core/services/agent_tool_router.dart';
import 'package:flutter_edge_lab/core/services/edge_ai_service.dart';

class _ChatBubbleItem {
  _ChatBubbleItem({
    required this.isUser,
    this.text = '',
    this.imageBytes,
    this.hasAudio = false,
    List<ToolExecutionLog>? toolLogs,
  }) : toolLogs = toolLogs ?? [];

  final bool isUser;
  String text;
  String thinking = '';
  final Uint8List? imageBytes;
  final bool hasAudio;
  final List<ToolExecutionLog> toolLogs;
}

class AgentStudioScreen extends StatefulWidget {
  const AgentStudioScreen({
    super.key,
    required this.edgeAi,
    required this.toolRouter,
    this.incomingPrompt,
    this.onIncomingPromptConsumed,
  });

  final EdgeAiService edgeAi;
  final AgentToolRouter toolRouter;
  final String? incomingPrompt;
  final VoidCallback? onIncomingPromptConsumed;

  @override
  State<AgentStudioScreen> createState() => _AgentStudioScreenState();
}

class _AgentStudioScreenState extends State<AgentStudioScreen> {
  final TextEditingController _inputCtrl = TextEditingController();
  final ScrollController _scrollCtrl = ScrollController();
  final List<_ChatBubbleItem> _messages = [];

  InferenceChat? _chat;
  String? _chatModelKey;
  Uint8List? _attachedImage;
  Uint8List? _attachedAudioWav;
  bool _isGenerating = false;
  bool _cancelRequested = false;

  static const _systemInstruction =
      'Te egy lokálisan, teljes egészében offline futó Gemma 4 multimodális AI kutatói asszisztens vagy. '
      'Eléred a lokális CellGemma-E4B biológiai perturbációs eszközeit és a Reachy Mini hang/gesztus hidat. '
      'Ha a felhasználó gyógyszerhatásra, CRISPR génkiütésre vagy géninformációra kérdez rá, hívd meg a megfelelő '
      'CellGemma eszközt, majd magyarázd el érthetően a felül- és alulszabályozott géneket és biológiai útvonalakat.';

  static const _medicalSystemInstruction =
      'Te egy lokálisan, 100%-ban offline futó MedGemma 2 E4B biomedikai és kutatói multimodális asszisztens vagy. '
      'Képes vagy orvosi szövegek, képek és hangfelvételek (WAV) elemzésére, valamint natív tool callinggal '
      'elérni a lokális CellGemma-E4B egysejtű perturbációs labort (gyógyszer, CRISPR, gén tudásgráf). '
      'Gyógyszerhatás vagy génkiütés kérdésénél hívd meg a CellGemma eszközt, majd értelmezd a mechanizmust. '
      'Minden válaszban tartsd szem előtt, hogy kutatási és oktatási célú segédlet vagy, NEM klinikai diagnosztikai eszköz.';

  @override
  void didUpdateWidget(covariant AgentStudioScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.incomingPrompt != null &&
        widget.incomingPrompt!.isNotEmpty &&
        widget.incomingPrompt != oldWidget.incomingPrompt) {
      _inputCtrl.text = widget.incomingPrompt!;
      widget.onIncomingPromptConsumed?.call();
    }
  }

  @override
  void dispose() {
    _chat?.close();
    _inputCtrl.dispose();
    _scrollCtrl.dispose();
    super.dispose();
  }

  Future<InferenceChat?> _ensureChat() async {
    final activeSpecName = widget.edgeAi.activeModelSpec?.name;
    final s = widget.edgeAi.settings;
    final desiredKey =
        '${activeSpecName ?? "default"}|img=${s.supportImage}|aud=${s.supportAudio}|think=${s.enableThinking}';

    if (_chat != null && widget.edgeAi.hasLoadedModel && _chatModelKey == desiredKey) {
      return _chat;
    }

    await _chat?.close();
    _chat = null;

    final model = widget.edgeAi.activeModel ?? await widget.edgeAi.loadActiveModel();
    if (model == null) return null;

    final isMedical = widget.edgeAi.isMedicalModelActive;
    _chat = await model.openChat(
      tools: AgentToolRouter.agentStudioTools,
      supportsFunctionCalls: true,
      supportImage: s.supportImage,
      supportAudio: s.supportAudio,
      enableThinking: s.enableThinking,
      modelType: ModelType.gemma4,
      systemInstruction: isMedical ? _medicalSystemInstruction : _systemInstruction,
    );
    _chatModelKey = desiredKey;
    return _chat;
  }

  Future<void> _pickImage() async {
    final file = await FilePicker.pickFile(type: FileType.image);
    if (file == null) return;
    final bytes = await file.readAsBytes();
    final normalized = await EdgeAiService.uprightAndSmallPng(bytes);
    setState(() => _attachedImage = normalized);
  }

  Future<void> _pickAudioWav() async {
    final file = await FilePicker.pickFile(
      type: FileType.custom,
      allowedExtensions: ['wav'],
    );
    if (file == null) return;
    final bytes = await file.readAsBytes();
    setState(() => _attachedAudioWav = bytes);
  }

  Future<void> _sendMessage([String? preset]) async {
    final text = (preset ?? _inputCtrl.text).trim();
    if (text.isEmpty && _attachedImage == null && _attachedAudioWav == null) return;
    if (_isGenerating) return;

    final chat = await _ensureChat();
    if (chat == null) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text(
            'Először telepítsd és töltsd be a MedGemma 2 E4B vagy Gemma 4 modellt a Modell Központ fülön!',
          ),
        ),
      );
      return;
    }

    final img = _attachedImage;
    final wav = _attachedAudioWav;
    _inputCtrl.clear();

    final assistantBubble = _ChatBubbleItem(isUser: false);
    setState(() {
      _messages.add(_ChatBubbleItem(
        isUser: true,
        text: text,
        imageBytes: img,
        hasAudio: wav != null,
      ));
      _messages.add(assistantBubble);
      _attachedImage = null;
      _attachedAudioWav = null;
      _isGenerating = true;
      _cancelRequested = false;
    });
    _scrollToBottom();

    try {
      final Message msg;
      if (img != null && wav != null) {
        msg = Message(text: text, imageBytes: img, audioBytes: wav, isUser: true);
      } else if (img != null) {
        msg = Message.withImages(text: text, imageBytes: [img], isUser: true);
      } else if (wav != null) {
        msg = Message.withAudio(text: text, audioBytes: wav, isUser: true);
      } else {
        msg = Message.text(text: text, isUser: true);
      }

      await chat.addQueryChunk(msg);

      final stream = chat.generateChatResponseWithTools(
        maxToolTurns: 6,
        isCancelled: () => _cancelRequested,
        onToolCall: (call) async {
          final result = await widget.toolRouter.executeStudioTool(call);
          if (mounted) {
            setState(() {
              assistantBubble.toolLogs.add(ToolExecutionLog(
                toolName: call.name,
                args: call.args,
                result: result,
                timestamp: DateTime.now(),
              ));
            });
          }
          return result;
        },
      );

      await for (final response in stream) {
        if (!mounted) break;
        setState(() {
          if (response is ThinkingResponse) {
            assistantBubble.thinking += response.content;
          } else if (response is TextResponse) {
            assistantBubble.text += response.token;
          }
        });
        _scrollToBottom();
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          assistantBubble.text += '\n[Hiba: $e]';
        });
      }
    } finally {
      if (mounted) {
        setState(() => _isGenerating = false);
      }
    }
  }

  Future<void> _stopGeneration() async {
    _cancelRequested = true;
    try {
      await _chat?.session.stopGeneration();
    } catch (_) {}
  }

  Future<void> _exportTranscript() async {
    final chat = _chat;
    if (chat == null) return;
    const codec = MessageTranscriptCodec();
    final encoded = jsonEncode(await codec.encode(chat.fullHistory));
    await Clipboard.setData(ClipboardData(text: encoded));
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(content: Text('Beszélgetés JSON átirata a vágólapra másolva!')),
    );
  }

  Future<void> _clearHistory() async {
    await _chat?.clearHistory();
    setState(() => _messages.clear());
  }

  void _scrollToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scrollCtrl.hasClients) {
        _scrollCtrl.animateTo(
          _scrollCtrl.position.maxScrollExtent,
          duration: const Duration(milliseconds: 180),
          curve: Curves.easeOut,
        );
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(20, 14, 20, 8),
          child: ListenableBuilder(
            listenable: widget.edgeAi,
            builder: (context, _) {
              final modelLabel = widget.edgeAi.activeModelDisplayName;
              final isMed = widget.edgeAi.isMedicalModelActive;
              return Row(
                children: [
                  Icon(
                    isMed ? Icons.medical_information_outlined : Icons.auto_awesome,
                    color: const Color(0xFF2DD4BF),
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      '$modelLabel Multimodális Ügynök (CellGemma Tool Calling)',
                      style: Theme.of(context).textTheme.titleMedium,
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                  IconButton(
                    tooltip: 'JSON átirat másolása (MessageTranscriptCodec)',
                    onPressed: _chat == null ? null : _exportTranscript,
                    icon: const Icon(Icons.copy_all_outlined),
                  ),
                  IconButton(
                    tooltip: 'Beszélgetés törlése',
                    onPressed: _messages.isEmpty ? null : _clearHistory,
                    icon: const Icon(Icons.delete_outline),
                  ),
                ],
              );
            },
          ),
        ),
        if (_messages.isEmpty)
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 8),
            child: Wrap(
              spacing: 8,
              runSpacing: 8,
              children: [
                ActionChip(
                  label: const Text('🧬 Panobinostat hatása (CellGemma Tahoe)'),
                  onPressed: () => _sendMessage(
                    'Futtass CellGemma előrejelzést Panobinostat (0.5 uM) gyógyszerre a tahoe adathalmazon, majd magyarázd el magyarul a hatásmechanizmust!',
                  ),
                ),
                ActionChip(
                  label: const Text('✂️ MYC CRISPR knockdown (K562)'),
                  onPressed: () => _sendMessage(
                    'Mi történik egy K562 sejtben MYC CRISPR knockdown hatására? Használd a CellGemma eszközt!',
                  ),
                ),
                ActionChip(
                  label: const Text('🩺 Biomedikai kivonat + génkeresés'),
                  onPressed: () => _sendMessage(
                    'Keress rá a TP53 gén funkciójára a CellGemma tudásgráfban, és foglald össze röviden magyarul (kutatási célra) a daganatbiológiai szerepét!',
                  ),
                ),
                ActionChip(
                  label: const Text('🤖 Reachy Mini üdvözlet'),
                  onPressed: () => _sendMessage(
                    'Küldj egy lelkes magyar üdvözlő üzenetet a Reachy Mini hídra!',
                  ),
                ),
              ],
            ),
          ),
        Expanded(
          child: ListView.builder(
            controller: _scrollCtrl,
            padding: const EdgeInsets.all(20),
            itemCount: _messages.length,
            itemBuilder: (context, idx) {
              final m = _messages[idx];
              return Align(
                alignment: m.isUser ? Alignment.centerRight : Alignment.centerLeft,
                child: Container(
                  constraints: const BoxConstraints(maxWidth: 780),
                  margin: const EdgeInsets.only(bottom: 12),
                  padding: const EdgeInsets.all(14),
                  decoration: BoxDecoration(
                    color: m.isUser ? cs.primary.withValues(alpha: 0.18) : const Color(0xFF141E38),
                    borderRadius: BorderRadius.circular(14),
                    border: Border.all(
                      color: m.isUser ? cs.primary.withValues(alpha: 0.4) : const Color(0xFF25345B),
                    ),
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      if (m.imageBytes != null) ...[
                        ClipRRect(
                          borderRadius: BorderRadius.circular(8),
                          child: Image.memory(m.imageBytes!, height: 150, fit: BoxFit.cover),
                        ),
                        const SizedBox(height: 8),
                      ],
                      if (m.hasAudio)
                        const Padding(
                          padding: EdgeInsets.only(bottom: 6),
                          child: Chip(
                            avatar: Icon(Icons.audiotrack, size: 16),
                            label: Text('WAV hangfájl csatolva'),
                          ),
                        ),
                      if (m.thinking.isNotEmpty)
                        ExpansionTile(
                          tilePadding: EdgeInsets.zero,
                          title: Text('Gondolkodási folyamat (${m.thinking.length} karakter)',
                              style: TextStyle(fontSize: 12, color: cs.tertiary)),
                          children: [
                            Text(m.thinking,
                                style: const TextStyle(fontSize: 12, color: Colors.white60)),
                          ],
                        ),
                      if (m.toolLogs.isNotEmpty)
                        Padding(
                          padding: const EdgeInsets.only(bottom: 8),
                          child: Wrap(
                            spacing: 6,
                            runSpacing: 6,
                            children: [
                              for (final log in m.toolLogs)
                                Chip(
                                  avatar: const Icon(Icons.build_circle_outlined, size: 16),
                                  label: Text('${log.toolName}(${log.args.keys.join(", ")})'),
                                ),
                            ],
                          ),
                        ),
                      SelectableText(
                        m.text.isEmpty && !m.isUser ? '...' : m.text,
                      ),
                    ],
                  ),
                ),
              );
            },
          ),
        ),
        Container(
          padding: const EdgeInsets.fromLTRB(16, 10, 16, 16),
          decoration: const BoxDecoration(
            color: Color(0xFF0E1528),
            border: Border(top: BorderSide(color: Color(0xFF243154))),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              if (_attachedImage != null || _attachedAudioWav != null)
                Padding(
                  padding: const EdgeInsets.only(bottom: 8),
                  child: Wrap(
                    spacing: 8,
                    children: [
                      if (_attachedImage != null)
                        InputChip(
                          avatar: const Icon(Icons.image, size: 16),
                          label: const Text('Kép csatolva (EXIF normalizált)'),
                          onDeleted: () => setState(() => _attachedImage = null),
                        ),
                      if (_attachedAudioWav != null)
                        InputChip(
                          avatar: const Icon(Icons.mic, size: 16),
                          label: const Text('WAV hang csatolva'),
                          onDeleted: () => setState(() => _attachedAudioWav = null),
                        ),
                    ],
                  ),
                ),
              Row(
                children: [
                  IconButton(
                    tooltip: 'Kép csatolása (Gemma 4 Vision)',
                    onPressed: _isGenerating ? null : _pickImage,
                    icon: const Icon(Icons.add_photo_alternate_outlined),
                  ),
                  IconButton(
                    tooltip: 'WAV hang csatolása (Gemma 4 Audio)',
                    onPressed: _isGenerating ? null : _pickAudioWav,
                    icon: const Icon(Icons.audio_file_outlined),
                  ),
                  Expanded(
                    child: TextField(
                      controller: _inputCtrl,
                      minLines: 1,
                      maxLines: 4,
                      onSubmitted: (_) => _sendMessage(),
                      decoration: const InputDecoration(
                        hintText: 'Kérdezz a helyi Gemma 4-től vagy kérj CellGemma elemzést...',
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  if (_isGenerating)
                    FilledButton.tonalIcon(
                      onPressed: _stopGeneration,
                      icon: const Icon(Icons.stop),
                      label: const Text('Stop'),
                    )
                  else
                    FilledButton.icon(
                      onPressed: () => _sendMessage(),
                      icon: const Icon(Icons.send),
                      label: const Text('Küldés'),
                    ),
                ],
              ),
            ],
          ),
        ),
      ],
    );
  }
}
