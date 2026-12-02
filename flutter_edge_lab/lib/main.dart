import 'package:flutter/material.dart';
import 'package:flutter_edge_lab/app/app_shell.dart';
import 'package:flutter_edge_lab/app/theme.dart';
import 'package:flutter_edge_lab/core/services/cellgemma_client.dart';
import 'package:flutter_edge_lab/core/services/commentary_bridge.dart';
import 'package:flutter_edge_lab/core/services/edge_ai_service.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();

  final edgeAi = EdgeAiService();
  await edgeAi.initialize();

  final cellGemma = CellGemmaClient(
    baseUrl: const String.fromEnvironment(
      'CELLGEMMA_API_URL',
      defaultValue: 'http://127.0.0.1:8420',
    ),
  );
  final commentaryBridge = CommentaryBridgeClient(
    baseUrl: const String.fromEnvironment(
      'COMMENTARY_BRIDGE_URL',
      defaultValue: 'http://127.0.0.1:8787',
    ),
  );

  runApp(
    GemmaEdgeCellLabApp(
      edgeAi: edgeAi,
      cellGemma: cellGemma,
      commentaryBridge: commentaryBridge,
    ),
  );
}

class GemmaEdgeCellLabApp extends StatelessWidget {
  const GemmaEdgeCellLabApp({
    super.key,
    required this.edgeAi,
    required this.cellGemma,
    required this.commentaryBridge,
  });

  final EdgeAiService edgeAi;
  final CellGemmaClient cellGemma;
  final CommentaryBridgeClient commentaryBridge;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Gemma 4 Edge & CellGemma Lab',
      debugShowCheckedModeBanner: false,
      theme: buildEdgeLabTheme(),
      home: EdgeLabAppShell(
        edgeAi: edgeAi,
        cellGemma: cellGemma,
        commentaryBridge: commentaryBridge,
      ),
    );
  }
}
