/// Strongly-typed data models for the local CellGemma-E4B FastAPI backend.
class CellGemmaHealth {
  const CellGemmaHealth({
    required this.online,
    required this.backend,
    required this.modelId,
    required this.isMock,
    required this.datasetsAvailable,
    this.error,
  });

  final bool online;
  final String backend;
  final String modelId;
  final bool isMock;
  final int datasetsAvailable;
  final String? error;
}

class CellGemmaDataset {
  const CellGemmaDataset({
    required this.id,
    required this.displayName,
    required this.category,
    this.assayType = '',
    this.cellContext = '',
    this.description = '',
    this.examplePerturbation = '',
    this.pearsonDeltaUnseen = 0.0,
  });

  final String id;
  final String displayName;
  final String category;
  final String assayType;
  final String cellContext;
  final String description;
  final String examplePerturbation;
  final double pearsonDeltaUnseen;

  factory CellGemmaDataset.fromJson(Map<String, dynamic> json) {
    return CellGemmaDataset(
      id: json['id'] as String? ?? '',
      displayName: json['display_name'] as String? ?? json['id'] as String? ?? '',
      category: json['category'] as String? ?? 'small_molecule',
      assayType: json['assay_type'] as String? ?? '',
      cellContext: json['cell_context'] as String? ?? '',
      description: json['description'] as String? ?? '',
      examplePerturbation: json['example_perturbation'] as String? ?? '',
      pearsonDeltaUnseen: (json['pearson_delta_unseen'] as num?)?.toDouble() ?? 0.0,
    );
  }
}

class GeneShiftItem {
  const GeneShiftItem({
    required this.gene,
    required this.direction,
    this.rankInStage1,
    required this.controlExpr,
    required this.predictedExpr,
    required this.predictedLfc,
    required this.residualDelta,
  });

  final String gene;
  final String direction;
  final int? rankInStage1;
  final double controlExpr;
  final double predictedExpr;
  final double predictedLfc;
  final double residualDelta;

  factory GeneShiftItem.fromJson(Map<String, dynamic> json) {
    return GeneShiftItem(
      gene: json['gene'] as String? ?? '',
      direction: json['direction'] as String? ?? 'up',
      rankInStage1: (json['rank_in_stage1'] as num?)?.toInt(),
      controlExpr: (json['control_expr'] as num?)?.toDouble() ?? 0.0,
      predictedExpr: (json['predicted_expr'] as num?)?.toDouble() ?? 0.0,
      predictedLfc: (json['predicted_lfc'] as num?)?.toDouble() ?? 0.0,
      residualDelta: (json['residual_delta'] as num?)?.toDouble() ?? 0.0,
    );
  }
}

class PathwaySummary {
  const PathwaySummary({
    required this.pathway,
    required this.matchedGenes,
    required this.meanLfc,
    required this.direction,
  });

  final String pathway;
  final List<String> matchedGenes;
  final double meanLfc;
  final String direction;

  factory PathwaySummary.fromJson(Map<String, dynamic> json) {
    final rawGenes = json['matched_genes'] as List<dynamic>? ?? const [];
    return PathwaySummary(
      pathway: json['pathway'] as String? ?? '',
      matchedGenes: rawGenes.map((e) => e.toString()).toList(),
      meanLfc: (json['mean_lfc'] as num?)?.toDouble() ?? 0.0,
      direction: json['direction'] as String? ?? 'neutral',
    );
  }
}

class CellGemmaPrediction {
  const CellGemmaPrediction({
    required this.dataset,
    required this.datasetDisplay,
    required this.perturbationText,
    required this.elapsedMs,
    required this.disclaimer,
    required this.backend,
    required this.isMock,
    required this.rawDegText,
    required this.decoderSource,
    required this.numGenes,
    required this.lfcL2Norm,
    required this.topUpregulated,
    required this.topDownregulated,
    required this.pathways,
  });

  final String dataset;
  final String datasetDisplay;
  final String perturbationText;
  final double elapsedMs;
  final String disclaimer;
  final String backend;
  final bool isMock;
  final String rawDegText;
  final String decoderSource;
  final int numGenes;
  final double lfcL2Norm;
  final List<GeneShiftItem> topUpregulated;
  final List<GeneShiftItem> topDownregulated;
  final List<PathwaySummary> pathways;

  factory CellGemmaPrediction.fromJson(Map<String, dynamic> json) {
    final stage1 = (json['stage1'] as Map<String, dynamic>?) ?? const {};
    final stage2 = (json['stage2'] as Map<String, dynamic>?) ?? const {};
    final analysis = (json['analysis'] as Map<String, dynamic>?) ?? const {};
    final stats = (analysis['stats'] as Map<String, dynamic>?) ?? const {};

    final upRaw = (analysis['top_upregulated'] as List<dynamic>?) ?? const [];
    final downRaw = (analysis['top_downregulated'] as List<dynamic>?) ?? const [];
    final pwRaw = (analysis['pathways'] as List<dynamic>?) ?? const [];

    return CellGemmaPrediction(
      dataset: json['dataset'] as String? ?? '',
      datasetDisplay: json['dataset_display'] as String? ?? json['dataset'] as String? ?? '',
      perturbationText: json['perturbation_text'] as String? ?? '',
      elapsedMs: (json['elapsed_ms'] as num?)?.toDouble() ?? 0.0,
      disclaimer: json['disclaimer'] as String? ??
          'Kutatási célú in-silico előrejelzés; laboratóriumi validáció szükséges.',
      backend: stage1['backend'] as String? ?? 'unknown',
      isMock: stage1['is_mock'] as bool? ?? false,
      rawDegText: stage1['raw_deg_text'] as String? ?? '',
      decoderSource: stage2['decoder_source'] as String? ?? 'unknown',
      numGenes: (stats['num_genes'] as num?)?.toInt() ?? 0,
      lfcL2Norm: (stats['lfc_l2_norm'] as num?)?.toDouble() ?? 0.0,
      topUpregulated: upRaw
          .map((e) => GeneShiftItem.fromJson(e as Map<String, dynamic>))
          .toList(),
      topDownregulated: downRaw
          .map((e) => GeneShiftItem.fromJson(e as Map<String, dynamic>))
          .toList(),
      pathways: pwRaw
          .map((e) => PathwaySummary.fromJson(e as Map<String, dynamic>))
          .toList(),
    );
  }

  /// Builds a concise prompt for local Gemma 4 / MedGemma 2 interpretation.
  String buildGemma4ExplanationPrompt() {
    final upSummary = topUpregulated
        .take(6)
        .map((g) => '+${g.gene} (${g.predictedLfc >= 0 ? "+" : ""}${g.predictedLfc.toStringAsFixed(2)})')
        .join(', ');
    final downSummary = topDownregulated
        .take(6)
        .map((g) => '-${g.gene} (${g.predictedLfc.toStringAsFixed(2)})')
        .join(', ');
    final pwSummary = pathways
        .take(4)
        .map((p) => '${p.pathway} [${p.direction}, mean LFC=${p.meanLfc.toStringAsFixed(2)}]')
        .join('; ');

    return 'Értelmezd magyarul ezt a CellGemma-E4B egysejtű perturbációs eredményt '
        '(adathalmaz: $datasetDisplay, backend: $backend):\n'
        'Perturbáció: $perturbationText\n'
        'Top felülszabályozott gének: ${upSummary.isEmpty ? "nincs" : upSummary}\n'
        'Top alulszabályozott gének: ${downSummary.isEmpty ? "nincs" : downSummary}\n'
        'Érintett útvonalak: ${pwSummary.isEmpty ? "nincs" : pwSummary}\n'
        'Magyarázd el a legvalószínűbb sejtbiológiai és farmakológiai hatásmechanizmust '
        '(kutatási célú összefoglalóként).';
  }
}
