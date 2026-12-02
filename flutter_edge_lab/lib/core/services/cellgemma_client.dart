import 'dart:convert';
import 'package:http/http.dart' as http;
import 'package:flutter_edge_lab/core/models/cellgemma_models.dart';

class CellGemmaClient {
  CellGemmaClient({
    String baseUrl = 'http://127.0.0.1:8420',
    http.Client? httpClient,
  })  : _baseUrl = baseUrl.endsWith('/') ? baseUrl.substring(0, baseUrl.length - 1) : baseUrl,
        _http = httpClient ?? http.Client();

  String _baseUrl;
  final http.Client _http;

  String get baseUrl => _baseUrl;

  void setBaseUrl(String url) {
    final cleaned = url.trim();
    _baseUrl = cleaned.endsWith('/') ? cleaned.substring(0, cleaned.length - 1) : cleaned;
  }

  Future<CellGemmaHealth> checkHealth() async {
    try {
      final res = await _http
          .get(Uri.parse('$_baseUrl/health'))
          .timeout(const Duration(seconds: 4));
      if (res.statusCode != 200) {
        return CellGemmaHealth(
          online: false,
          backend: 'offline',
          modelId: '',
          isMock: true,
          datasetsAvailable: 0,
          error: 'HTTP ${res.statusCode}',
        );
      }
      final data = jsonDecode(res.body) as Map<String, dynamic>;
      return CellGemmaHealth(
        online: true,
        backend: data['backend'] as String? ?? 'unknown',
        modelId: data['model_id'] as String? ?? '',
        isMock: data['is_mock'] as bool? ?? false,
        datasetsAvailable: (data['datasets_available'] as num?)?.toInt() ?? 0,
      );
    } catch (e) {
      return CellGemmaHealth(
        online: false,
        backend: 'offline',
        modelId: '',
        isMock: true,
        datasetsAvailable: 0,
        error: e.toString(),
      );
    }
  }

  Future<Map<String, dynamic>> fetchHardware() async {
    final res = await _http
        .get(Uri.parse('$_baseUrl/hardware'))
        .timeout(const Duration(seconds: 6));
    if (res.statusCode != 200) {
      throw Exception('Hardware endpoint failed: ${res.statusCode}');
    }
    return jsonDecode(res.body) as Map<String, dynamic>;
  }

  Future<List<CellGemmaDataset>> fetchDatasets() async {
    final res = await _http
        .get(Uri.parse('$_baseUrl/datasets'))
        .timeout(const Duration(seconds: 6));
    if (res.statusCode != 200) {
      throw Exception('Datasets endpoint failed: ${res.statusCode}');
    }
    final data = jsonDecode(res.body) as Map<String, dynamic>;
    final list = data['datasets'] as List<dynamic>;
    return list
        .map((e) => CellGemmaDataset.fromJson(e as Map<String, dynamic>))
        .toList();
  }

  Future<List<Map<String, String>>> searchGenes(String query, {int limit = 10}) async {
    final uri = Uri.parse('$_baseUrl/genes/search').replace(
      queryParameters: {'q': query, 'limit': '$limit'},
    );
    final res = await _http.get(uri).timeout(const Duration(seconds: 15));
    if (res.statusCode != 200) {
      throw Exception('Gene search failed: ${res.statusCode}');
    }
    final data = jsonDecode(res.body) as Map<String, dynamic>;
    final rows = data['results'] as List<dynamic>;
    return rows
        .map((e) => Map<String, String>.from(e as Map))
        .toList();
  }

  Future<CellGemmaPrediction> predict({
    required String dataset,
    required String perturbationType,
    String? drugName,
    String? drugSmiles,
    String? concentration,
    List<String> geneSymbols = const [],
    String? clinicalTreatment,
    int cellIdx = 0,
    int topN = 15,
  }) async {
    final body = {
      'dataset': dataset,
      'perturbation_type': perturbationType,
      'drug_name': drugName,
      'drug_smiles': drugSmiles,
      'concentration': concentration,
      'gene_symbols': geneSymbols,
      'clinical_treatment': clinicalTreatment,
      'cell_idx': cellIdx,
      'top_n': topN,
    };

    final res = await _http
        .post(
          Uri.parse('$_baseUrl/predict'),
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode(body),
        )
        .timeout(const Duration(seconds: 180));

    if (res.statusCode != 200) {
      throw Exception('CellGemma API hiba (${res.statusCode}): ${res.body}');
    }
    final data = jsonDecode(res.body) as Map<String, dynamic>;
    return CellGemmaPrediction.fromJson(data);
  }
}
