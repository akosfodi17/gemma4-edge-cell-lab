import 'dart:convert';
import 'package:http/http.dart' as http;

/// Connects Live Commentator & Agent Studio to the local Voice/TTS & Reachy Mini bridge.
class CommentaryBridgeClient {
  CommentaryBridgeClient({
    String baseUrl = 'http://127.0.0.1:8787',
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

  Future<bool> checkOnline() async {
    try {
      final res = await _http
          .get(Uri.parse('$_baseUrl/health'))
          .timeout(const Duration(seconds: 3));
      return res.statusCode == 200;
    } catch (_) {
      return false;
    }
  }

  Future<Map<String, dynamic>> sendCommentary({
    required String text,
    String mood = 'excited',
    bool speak = true,
  }) async {
    final res = await _http
        .post(
          Uri.parse('$_baseUrl/commentary'),
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode({
            'text': text,
            'mood': mood,
            'source': 'flutter_edge_lab',
            'speak': speak,
          }),
        )
        .timeout(const Duration(seconds: 8));
    if (res.statusCode != 200) {
      throw Exception('Voice/Reachy bridge error: ${res.statusCode}');
    }
    return jsonDecode(res.body) as Map<String, dynamic>;
  }
}
