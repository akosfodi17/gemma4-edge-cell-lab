import 'package:flutter_edge_lab/core/models/cellgemma_models.dart';
import 'package:flutter_edge_lab/core/models/edge_model_config.dart';
import 'package:flutter_edge_lab/core/services/edge_ai_service.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('CellGemmaPrediction parses JSON and builds Gemma 4 handoff prompt', () {
    final json = {
      'dataset': 'tahoe',
      'dataset_display': 'Tahoe-100M (Cancer Drug Screen)',
      'perturbation_text': 'Drug name: Panobinostat',
      'elapsed_ms': 42.5,
      'disclaimer': 'Research only.',
      'stage1': {
        'backend': 'mock-demo',
        'is_mock': true,
        'raw_deg_text': '+CDKN1A -MYC',
      },
      'stage2': {
        'decoder_source': 'huggingface',
      },
      'analysis': {
        'stats': {
          'num_genes': 19720,
          'lfc_l2_norm': 4.12,
        },
        'top_upregulated': [
          {
            'gene': 'CDKN1A',
            'direction': 'up',
            'rank_in_stage1': 1,
            'control_expr': 1.0,
            'predicted_expr': 2.4,
            'predicted_lfc': 1.4,
            'residual_delta': 1.3,
          },
        ],
        'top_downregulated': [
          {
            'gene': 'MYC',
            'direction': 'down',
            'rank_in_stage1': 1,
            'control_expr': 3.0,
            'predicted_expr': 1.5,
            'predicted_lfc': -1.5,
            'residual_delta': -1.4,
          },
        ],
        'pathways': [
          {
            'pathway': 'Cell Cycle & Proliferation (G2M/E2F)',
            'matched_genes': ['MYC'],
            'mean_lfc': -1.5,
            'direction': 'repressed',
          },
        ],
      },
    };

    final pred = CellGemmaPrediction.fromJson(json);
    expect(pred.dataset, 'tahoe');
    expect(pred.numGenes, 19720);
    expect(pred.topUpregulated.first.gene, 'CDKN1A');
    expect(pred.topDownregulated.first.gene, 'MYC');

    final prompt = pred.buildGemma4ExplanationPrompt();
    expect(prompt, contains('Panobinostat'));
    expect(prompt, contains('+CDKN1A'));
    expect(prompt, contains('-MYC'));
  });

  test('EdgeAiService cosineSimilarity computes exact values', () {
    expect(EdgeAiService.cosineSimilarity([1, 0], [1, 0]), closeTo(1.0, 1e-6));
    expect(EdgeAiService.cosineSimilarity([1, 0], [0, 1]), closeTo(0.0, 1e-6));
    expect(EdgeAiService.cosineSimilarity([1, 0], [-1, 0]), closeTo(-1.0, 1e-6));
  });

  test('EdgeModelProfile includes MedGemma 2 E4B LiteRT-LM and Gemma 4 defaults', () {
    final profiles = EdgeModelProfile.defaults;
    final med = profiles.firstWhere((p) => p.id == 'medgemma-2-e4b');
    expect(med.isMedical, isTrue);
    expect(med.requiresHfToken, isTrue);
    expect(med.hfRepo, 'litert-community/medgemma-2-e4b-it-litert-lm');
    expect(med.hfFile, 'medgemma-2-e4b-it.litertlm');

    final g4 = profiles.firstWhere((p) => p.id == 'gemma-4-e2b');
    expect(g4.isMedical, isFalse);
    expect(g4.requiresHfToken, isFalse);
    expect(g4.variant, isNotNull);

    final svc = EdgeAiService();
    expect(svc.hasConfiguredHfToken, isFalse);
    svc.setHuggingFaceToken('hf_test_token');
    expect(svc.hasConfiguredHfToken, isTrue);
    svc.setHuggingFaceToken('   ');
    expect(svc.hasConfiguredHfToken, isFalse);
  });
}
