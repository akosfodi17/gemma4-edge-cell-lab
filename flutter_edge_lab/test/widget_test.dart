import 'package:flutter/material.dart';
import 'package:flutter_edge_lab/core/services/cellgemma_client.dart';
import 'package:flutter_edge_lab/core/services/commentary_bridge.dart';
import 'package:flutter_edge_lab/core/services/edge_ai_service.dart';
import 'package:flutter_edge_lab/main.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  testWidgets('GemmaEdgeCellLabApp renders all 5 workspaces cleanly', (tester) async {
    tester.view.physicalSize = const Size(1280, 900);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);

    final mockHttp = MockClient((req) async => http.Response('{}', 503));
    final app = GemmaEdgeCellLabApp(
      edgeAi: EdgeAiService(),
      cellGemma: CellGemmaClient(httpClient: mockHttp),
      commentaryBridge: CommentaryBridgeClient(httpClient: mockHttp),
    );

    await tester.pumpWidget(app);
    await tester.pumpAndSettle();

    expect(find.text('Gemma 4 Edge & CellGemma Lab'), findsOneWidget);
    expect(find.text('Modell Központ'), findsOneWidget);
    expect(find.text('Gemma 4 Ügynök'), findsOneWidget);
    expect(find.text('Fotórendező'), findsOneWidget);
    expect(find.text('Élő Kommentár'), findsOneWidget);
    expect(find.text('CellGemma Labor'), findsOneWidget);
  });
}
