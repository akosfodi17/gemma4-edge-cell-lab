import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_edge_lab/core/services/cellgemma_client.dart';
import 'package:flutter_edge_lab/core/services/commentary_bridge.dart';

class ToolExecutionLog {
  const ToolExecutionLog({
    required this.toolName,
    required this.args,
    required this.result,
    required this.timestamp,
  });

  final String toolName;
  final Map<String, dynamic> args;
  final Map<String, dynamic> result;
  final DateTime timestamp;
}

/// Defines native Gemma 4 LiteRT-LM [Tool] schemas and routes calls to local services.
class AgentToolRouter {
  AgentToolRouter({
    required this.cellGemmaClient,
    required this.commentaryBridge,
  });

  final CellGemmaClient cellGemmaClient;
  final CommentaryBridgeClient commentaryBridge;

  /// Tools exposed in the main Agent Studio (CellGemma Lab + Reachy Mini + System).
  static const List<Tool> agentStudioTools = [
    Tool(
      name: 'predict_drug_perturbation',
      description:
          'Run local CellGemma-E4B (Stage 1 + ExpressionDecoder) to predict single-cell '
          'gene expression changes (+GENE/-GENE, LFC, pathways) for a drug.',
      parameters: {
        'type': 'object',
        'properties': {
          'dataset': {
            'type': 'string',
            'enum': ['tahoe', 'sciplex', 'emeraldbay', 'l1000'],
            'description': 'Drug dataset decoder (default: tahoe).',
          },
          'drug_name': {
            'type': 'string',
            'description': 'Name of the drug (e.g. Panobinostat, Vorinostat).',
          },
          'drug_smiles': {
            'type': 'string',
            'description': 'Optional SMILES string.',
          },
          'concentration': {
            'type': 'string',
            'description': 'Dose with explicit units (e.g. 0.5 uM).',
          },
        },
        'required': ['drug_name'],
      },
    ),
    Tool(
      name: 'predict_gene_knockdown',
      description:
          'Run local CellGemma-E4B for single or dual CRISPR gene knockdowns using official '
          'knowledge-graph sentences.',
      parameters: {
        'type': 'object',
        'properties': {
          'dataset': {
            'type': 'string',
            'enum': ['k562', 'hepg2', 'jurkat', 'rpe1', 'norman', 'vcc'],
            'description': 'CRISPR dataset decoder (default: k562).',
          },
          'gene_symbols': {
            'type': 'array',
            'items': {'type': 'string'},
            'description': 'Uppercase HGNC gene symbols (e.g. ["MYC"]).',
          },
        },
        'required': ['gene_symbols'],
      },
    ),
    Tool(
      name: 'lookup_gene_knowledge',
      description: 'Look up CellGemma knowledge-graph functional summary for a human gene.',
      parameters: {
        'type': 'object',
        'properties': {
          'query': {
            'type': 'string',
            'description': 'HGNC gene symbol or keyword (e.g. MYC, TP53, IFNG).',
          },
        },
        'required': ['query'],
      },
    ),
    Tool(
      name: 'emit_reachy_reaction',
      description:
          'Send a short spoken commentary and mood gesture (excited, analytical, surprised, calm) '
          'to the local Voice/TTS and Reachy Mini bridge.',
      parameters: {
        'type': 'object',
        'properties': {
          'text': {'type': 'string', 'description': 'Short spoken sentence.'},
          'mood': {
            'type': 'string',
            'enum': ['excited', 'analytical', 'surprised', 'calm'],
          },
        },
        'required': ['text'],
      },
    ),
    Tool(
      name: 'get_local_time',
      description: 'Return the current local device date and time.',
      parameters: {'type': 'object', 'properties': {}},
    ),
  ];

  /// Tool schema specifically for the Photo Sorter workspace (inspired by the FlutterDev Gemma 4 demo).
  static const List<Tool> photoSorterTools = [
    Tool(
      name: 'classify_and_plan_photo',
      description:
          'Classify the given image into an album folder, assign descriptive tags, and explain why.',
      parameters: {
        'type': 'object',
        'properties': {
          'album': {
            'type': 'string',
            'description':
                'Short folder-safe album name (e.g. Nature, Portraits, Documents, Food, Architecture, Pets, Science, Other).',
          },
          'tags': {
            'type': 'array',
            'items': {'type': 'string'},
            'description': '3-5 concise searchable tags.',
          },
          'caption': {
            'type': 'string',
            'description': 'One concise sentence describing the photo.',
          },
          'confidence': {
            'type': 'string',
            'enum': ['high', 'medium', 'low'],
          },
        },
        'required': ['album', 'tags', 'caption'],
      },
    ),
  ];

  Future<Map<String, dynamic>> executeStudioTool(FunctionCallResponse call) async {
    final args = call.args;
    try {
      switch (call.name) {
        case 'predict_drug_perturbation':
          final pred = await cellGemmaClient.predict(
            dataset: (args['dataset'] as String?) ?? 'tahoe',
            perturbationType: 'small_molecule',
            drugName: (args['drug_name'] as String?) ?? 'Panobinostat',
            drugSmiles: args['drug_smiles'] as String?,
            concentration: (args['concentration'] as String?) ?? '0.5 uM',
            topN: 6,
          );
          return {
            'status': 'ok',
            'dataset': pred.dataset,
            'backend': pred.backend,
            'is_mock': pred.isMock,
            'lfc_l2_norm': pred.lfcL2Norm,
            'top_upregulated': pred.topUpregulated
                .take(6)
                .map((g) => {'gene': g.gene, 'lfc': g.predictedLfc})
                .toList(),
            'top_downregulated': pred.topDownregulated
                .take(6)
                .map((g) => {'gene': g.gene, 'lfc': g.predictedLfc})
                .toList(),
            'top_pathways': pred.pathways
                .take(4)
                .map((p) => {'pathway': p.pathway, 'direction': p.direction, 'mean_lfc': p.meanLfc})
                .toList(),
          };

        case 'predict_gene_knockdown':
          final rawGenes = args['gene_symbols'];
          final genes = rawGenes is List
              ? rawGenes.map((e) => e.toString().toUpperCase()).toList()
              : [rawGenes.toString().toUpperCase()];
          final pred = await cellGemmaClient.predict(
            dataset: (args['dataset'] as String?) ?? 'k562',
            perturbationType: 'crispr',
            geneSymbols: genes,
            topN: 6,
          );
          return {
            'status': 'ok',
            'dataset': pred.dataset,
            'backend': pred.backend,
            'is_mock': pred.isMock,
            'top_upregulated': pred.topUpregulated
                .take(6)
                .map((g) => {'gene': g.gene, 'lfc': g.predictedLfc})
                .toList(),
            'top_downregulated': pred.topDownregulated
                .take(6)
                .map((g) => {'gene': g.gene, 'lfc': g.predictedLfc})
                .toList(),
            'top_pathways': pred.pathways
                .take(4)
                .map((p) => {'pathway': p.pathway, 'direction': p.direction, 'mean_lfc': p.meanLfc})
                .toList(),
          };

        case 'lookup_gene_knowledge':
          final query = (args['query'] as String?) ?? 'MYC';
          final hits = await cellGemmaClient.searchGenes(query, limit: 4);
          return {'status': 'ok', 'query': query, 'matches': hits};

        case 'emit_reachy_reaction':
          final text = (args['text'] as String?) ?? '';
          final mood = (args['mood'] as String?) ?? 'excited';
          final res = await commentaryBridge.sendCommentary(text: text, mood: mood);
          return {'status': 'ok', 'bridge': res};

        case 'get_local_time':
          return {'status': 'ok', 'local_time': DateTime.now().toIso8601String()};

        default:
          return {'status': 'error', 'message': 'Ismeretlen eszköz: ${call.name}'};
      }
    } catch (e) {
      return {'status': 'error', 'tool': call.name, 'message': e.toString()};
    }
  }
}
