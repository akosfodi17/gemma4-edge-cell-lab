import 'dart:convert';

import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_edge_lab/core/services/agent_tool_router.dart';
import 'package:flutter_edge_lab/core/services/cellgemma_client.dart';
import 'package:flutter_edge_lab/core/services/commentary_bridge.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  test('AgentToolRouter routes get_local_time and predict_drug_perturbation', () async {
    final mockHttp = MockClient((req) async {
      if (req.url.path.endsWith('/predict')) {
        return http.Response(
          jsonEncode({
            'dataset': 'tahoe',
            'dataset_display': 'Tahoe-100M',
            'perturbation_text': 'Drug name: Panobinostat',
            'elapsed_ms': 12.0,
            'disclaimer': 'Research only',
            'stage1': {'backend': 'mock-demo', 'is_mock': true, 'raw_deg_text': '+CDKN1A -MYC'},
            'stage2': {'decoder_source': 'offline_demo'},
            'analysis': {
              'stats': {'num_genes': 100, 'lfc_l2_norm': 2.5},
              'top_upregulated': [
                {
                  'gene': 'CDKN1A',
                  'direction': 'up',
                  'control_expr': 1.0,
                  'predicted_expr': 2.2,
                  'predicted_lfc': 1.2,
                  'residual_delta': 1.1,
                }
              ],
              'top_downregulated': [
                {
                  'gene': 'MYC',
                  'direction': 'down',
                  'control_expr': 2.5,
                  'predicted_expr': 1.2,
                  'predicted_lfc': -1.3,
                  'residual_delta': -1.2,
                }
              ],
              'pathways': [],
            },
          }),
          200,
        );
      }
      return http.Response('not found', 404);
    });

    final router = AgentToolRouter(
      cellGemmaClient: CellGemmaClient(httpClient: mockHttp),
      commentaryBridge: CommentaryBridgeClient(httpClient: mockHttp),
    );

    final timeRes = await router.executeStudioTool(
      const FunctionCallResponse(name: 'get_local_time', args: {}),
    );
    expect(timeRes['status'], 'ok');
    expect(timeRes['local_time'], isNotEmpty);

    final drugRes = await router.executeStudioTool(
      const FunctionCallResponse(
        name: 'predict_drug_perturbation',
        args: {'drug_name': 'Panobinostat', 'dataset': 'tahoe'},
      ),
    );
    expect(drugRes['status'], 'ok');
    expect(drugRes['dataset'], 'tahoe');
    expect((drugRes['top_upregulated'] as List).first['gene'], 'CDKN1A');
  });
}
