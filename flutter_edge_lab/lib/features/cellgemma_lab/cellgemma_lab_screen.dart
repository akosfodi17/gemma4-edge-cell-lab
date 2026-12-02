import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter_edge_lab/core/models/cellgemma_models.dart';
import 'package:flutter_edge_lab/core/services/cellgemma_client.dart';

class CellGemmaLabScreen extends StatefulWidget {
  const CellGemmaLabScreen({
    super.key,
    required this.client,
    required this.onAskGemma4,
  });

  final CellGemmaClient client;
  final ValueChanged<String> onAskGemma4;

  @override
  State<CellGemmaLabScreen> createState() => _CellGemmaLabScreenState();
}

class _CellGemmaLabScreenState extends State<CellGemmaLabScreen> {
  List<CellGemmaDataset> _datasets = [];
  String _selectedDataset = 'tahoe';
  String _perturbationType = 'small_molecule';
  final TextEditingController _drugCtrl = TextEditingController(text: 'Panobinostat');
  final TextEditingController _smilesCtrl =
      TextEditingController(text: 'Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1');
  final TextEditingController _concCtrl = TextEditingController(text: '0.5 uM');
  final TextEditingController _genesCtrl = TextEditingController(text: 'MYC');
  final TextEditingController _clinicalCtrl =
      TextEditingController(text: 'Anti-PD-1 immunotherapy');

  CellGemmaPrediction? _prediction;
  bool _loading = false;
  String? _error;

  @override
  void initState() {
    super.initState();
    _loadDatasets();
  }

  @override
  void dispose() {
    _drugCtrl.dispose();
    _smilesCtrl.dispose();
    _concCtrl.dispose();
    _genesCtrl.dispose();
    _clinicalCtrl.dispose();
    super.dispose();
  }

  Future<void> _loadDatasets() async {
    try {
      final ds = await widget.client.fetchDatasets();
      if (!mounted) return;
      setState(() {
        _datasets = ds;
        _error = null;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() => _error = 'CellGemma szerver nem elérhető (${widget.client.baseUrl}). '
          'Indítsd el lokálisan: cellgemma-lab serve');
    }
  }

  Future<void> _runPrediction() async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final genes = _genesCtrl.text
          .split(',')
          .map((e) => e.trim().toUpperCase())
          .where((e) => e.isNotEmpty)
          .toList();

      final pred = await widget.client.predict(
        dataset: _selectedDataset,
        perturbationType: _perturbationType,
        drugName: _drugCtrl.text.trim(),
        drugSmiles: _smilesCtrl.text.trim(),
        concentration: _concCtrl.text.trim(),
        geneSymbols: genes,
        clinicalTreatment: _clinicalCtrl.text.trim(),
      );
      if (!mounted) return;
      setState(() => _prediction = pred);
    } catch (e) {
      if (!mounted) return;
      setState(() => _error = e.toString());
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    final pred = _prediction;

    return ListView(
      padding: const EdgeInsets.all(20),
      children: [
        Card(
          child: Padding(
            padding: const EdgeInsets.all(18),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Text('🧬 CellGemma-E4B Egysejtű Perturbációs Labor',
                        style: Theme.of(context).textTheme.titleMedium),
                    IconButton(
                      tooltip: 'Adathalmazok újratöltése',
                      onPressed: _loadDatasets,
                      icon: const Icon(Icons.refresh),
                    ),
                  ],
                ),
                const SizedBox(height: 6),
                const Text(
                  '2-lépcsős biológiai motor: Stage 1 (CellGemma-E4B rangsorolt +GÉN/-GÉN) → '
                  'Stage 2 (ExpressionDecoder folyamatos LFC vektor) → Gemma 4 biológiai magyarázat.',
                  style: TextStyle(fontSize: 12, color: Colors.white70),
                ),
                const SizedBox(height: 14),
                Wrap(
                  spacing: 12,
                  runSpacing: 12,
                  children: [
                    DropdownMenu<String>(
                      width: 300,
                      label: const Text('ExpressionDecoder (13 hivatalos)'),
                      initialSelection: _selectedDataset,
                      dropdownMenuEntries: (_datasets.isEmpty
                              ? const [
                                  DropdownMenuEntry(value: 'tahoe', label: 'tahoe — Tahoe-100M'),
                                  DropdownMenuEntry(value: 'k562', label: 'k562 — Nadig/Replogle K562'),
                                  DropdownMenuEntry(value: 'sciplex', label: 'sciplex — SciPlex 3'),
                                  DropdownMenuEntry(value: 'parse', label: 'parse — Parse 10M PBMC'),
                                ]
                              : _datasets
                                  .map((d) => DropdownMenuEntry(
                                        value: d.id,
                                        label: '${d.id} — ${d.displayName}',
                                      ))
                                  .toList()),
                      onSelected: (v) {
                        if (v == null) return;
                        final match = _datasets.where((d) => d.id == v).firstOrNull;
                        setState(() {
                          _selectedDataset = v;
                          if (match != null) {
                            _perturbationType = match.category;
                          }
                        });
                      },
                    ),
                    DropdownMenu<String>(
                      width: 240,
                      label: const Text('Perturbáció típusa'),
                      initialSelection: _perturbationType,
                      dropdownMenuEntries: const [
                        DropdownMenuEntry(value: 'small_molecule', label: 'Gyógyszer (Small Molecule)'),
                        DropdownMenuEntry(value: 'crispr', label: 'CRISPR gén knockdown'),
                        DropdownMenuEntry(value: 'cytokine', label: 'Citokin stimuláció'),
                        DropdownMenuEntry(value: 'clinical', label: 'Klinikai terápia'),
                      ],
                      onSelected: (v) {
                        if (v != null) setState(() => _perturbationType = v);
                      },
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                if (_perturbationType == 'small_molecule') ...[
                  Row(
                    children: [
                      Expanded(
                        child: TextField(
                          controller: _drugCtrl,
                          decoration: const InputDecoration(labelText: 'Gyógyszer neve'),
                        ),
                      ),
                      const SizedBox(width: 12),
                      SizedBox(
                        width: 160,
                        child: TextField(
                          controller: _concCtrl,
                          decoration: const InputDecoration(labelText: 'Koncentráció'),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 10),
                  TextField(
                    controller: _smilesCtrl,
                    decoration: const InputDecoration(labelText: 'SMILES szerkezet (ajánlott)'),
                  ),
                ] else if (_perturbationType == 'crispr' || _perturbationType == 'cytokine') ...[
                  TextField(
                    controller: _genesCtrl,
                    decoration: const InputDecoration(
                      labelText: 'HGNC gén szimbólum(ok), vesszővel (pl. MYC vagy MYC, TP53)',
                    ),
                  ),
                ] else ...[
                  TextField(
                    controller: _clinicalCtrl,
                    decoration: const InputDecoration(labelText: 'Klinikai kezelés neve'),
                  ),
                ],
                const SizedBox(height: 14),
                Wrap(
                  spacing: 12,
                  children: [
                    FilledButton.icon(
                      onPressed: _loading ? null : _runPrediction,
                      icon: _loading
                          ? const SizedBox(
                              width: 16,
                              height: 16,
                              child: CircularProgressIndicator(strokeWidth: 2),
                            )
                          : const Icon(Icons.biotech),
                      label: const Text('CellGemma Predikció Futtatása'),
                    ),
                    if (pred != null)
                      FilledButton.tonalIcon(
                        onPressed: () => widget.onAskGemma4(pred.buildGemma4ExplanationPrompt()),
                        icon: const Icon(Icons.psychology_outlined),
                        label: const Text('Magyarázd el helyi Gemma 4-gyel!'),
                      ),
                  ],
                ),
              ],
            ),
          ),
        ),
        if (_error != null) ...[
          const SizedBox(height: 12),
          Card(
            color: cs.error.withValues(alpha: 0.15),
            child: Padding(
              padding: const EdgeInsets.all(14),
              child: Text(_error!, style: TextStyle(color: cs.error)),
            ),
          ),
        ],
        if (pred != null) ...[
          const SizedBox(height: 16),
          Wrap(
            spacing: 10,
            runSpacing: 10,
            children: [
              Chip(label: Text('Adathalmaz: ${pred.datasetDisplay}')),
              Chip(label: Text('Backend: ${pred.backend}${pred.isMock ? " (Demo)" : ""}')),
              Chip(label: Text('Decoder: ${pred.decoderSource}')),
              Chip(label: Text('Gének: ${pred.numGenes}')),
              Chip(label: Text('LFC L2: ${pred.lfcL2Norm.toStringAsFixed(2)}')),
              Chip(label: Text('${pred.elapsedMs.toStringAsFixed(0)} ms')),
            ],
          ),
          const SizedBox(height: 14),
          LayoutBuilder(
            builder: (context, box) {
              final wide = box.maxWidth > 760;
              final upCard = _GeneShiftCard(
                title: '▲ Felülszabályozott gének (+GENE)',
                items: pred.topUpregulated,
                color: const Color(0xFF34D399),
              );
              final downCard = _GeneShiftCard(
                title: '▼ Alulszabályozott gének (-GENE)',
                items: pred.topDownregulated,
                color: const Color(0xFFFB7185),
              );
              if (wide) {
                return Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Expanded(child: upCard),
                    const SizedBox(width: 14),
                    Expanded(child: downCard),
                  ],
                );
              }
              return Column(children: [upCard, const SizedBox(height: 14), downCard]);
            },
          ),
          const SizedBox(height: 14),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text('Érintett biológiai útvonalak (Hallmark Signatures)',
                      style: Theme.of(context).textTheme.titleSmall),
                  const SizedBox(height: 10),
                  for (final pw in pred.pathways.take(6))
                    Padding(
                      padding: const EdgeInsets.symmetric(vertical: 4),
                      child: Row(
                        children: [
                          Expanded(child: Text(pw.pathway)),
                          Text(
                            '${pw.direction} (${pw.meanLfc >= 0 ? "+" : ""}${pw.meanLfc.toStringAsFixed(3)})',
                            style: TextStyle(
                              fontWeight: FontWeight.bold,
                              color: pw.meanLfc >= 0
                                  ? const Color(0xFF34D399)
                                  : const Color(0xFFFB7185),
                            ),
                          ),
                        ],
                      ),
                    ),
                  const SizedBox(height: 10),
                  Text('⚠️ ${pred.disclaimer}',
                      style: const TextStyle(fontSize: 11, color: Colors.white54)),
                ],
              ),
            ),
          ),
        ],
      ],
    );
  }
}

class _GeneShiftCard extends StatelessWidget {
  const _GeneShiftCard({
    required this.title,
    required this.items,
    required this.color,
  });

  final String title;
  final List<GeneShiftItem> items;
  final Color color;

  @override
  Widget build(BuildContext context) {
    final maxAbs = items.isEmpty
        ? 1.0
        : items.map((e) => e.predictedLfc.abs()).reduce(math.max).clamp(0.01, 100.0);
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(title, style: TextStyle(fontWeight: FontWeight.bold, color: color)),
            const SizedBox(height: 10),
            for (final g in items.take(10))
              Padding(
                padding: const EdgeInsets.symmetric(vertical: 4),
                child: Row(
                  children: [
                    SizedBox(
                      width: 82,
                      child: Text(g.gene, style: const TextStyle(fontFamily: 'monospace')),
                    ),
                    Expanded(
                      child: ClipRRect(
                        borderRadius: BorderRadius.circular(6),
                        child: LinearProgressIndicator(
                          value: (g.predictedLfc.abs() / maxAbs).clamp(0.0, 1.0),
                          minHeight: 9,
                          color: color,
                          backgroundColor: const Color(0xFF0B1020),
                        ),
                      ),
                    ),
                    const SizedBox(width: 8),
                    SizedBox(
                      width: 58,
                      child: Text(
                        '${g.predictedLfc >= 0 ? "+" : ""}${g.predictedLfc.toStringAsFixed(2)}',
                        textAlign: TextAlign.right,
                        style: TextStyle(color: color, fontWeight: FontWeight.w600),
                      ),
                    ),
                  ],
                ),
              ),
          ],
        ),
      ),
    );
  }
}
