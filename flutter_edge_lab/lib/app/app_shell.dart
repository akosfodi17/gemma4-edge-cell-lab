import 'package:flutter/material.dart';
import 'package:flutter_edge_lab/core/services/agent_tool_router.dart';
import 'package:flutter_edge_lab/core/services/cellgemma_client.dart';
import 'package:flutter_edge_lab/core/services/commentary_bridge.dart';
import 'package:flutter_edge_lab/core/services/edge_ai_service.dart';
import 'package:flutter_edge_lab/features/agent_studio/agent_studio_screen.dart';
import 'package:flutter_edge_lab/features/cellgemma_lab/cellgemma_lab_screen.dart';
import 'package:flutter_edge_lab/features/live_commentator/live_commentator_screen.dart';
import 'package:flutter_edge_lab/features/model_hub/model_hub_screen.dart';
import 'package:flutter_edge_lab/features/photo_sorter/photo_sorter_screen.dart';

class EdgeLabAppShell extends StatefulWidget {
  const EdgeLabAppShell({
    super.key,
    required this.edgeAi,
    required this.cellGemma,
    required this.commentaryBridge,
  });

  final EdgeAiService edgeAi;
  final CellGemmaClient cellGemma;
  final CommentaryBridgeClient commentaryBridge;

  @override
  State<EdgeLabAppShell> createState() => _EdgeLabAppShellState();
}

class _EdgeLabAppShellState extends State<EdgeLabAppShell> {
  int _selectedIndex = 0;
  String? _pendingAgentPrompt;
  late final AgentToolRouter _toolRouter;

  @override
  void initState() {
    super.initState();
    _toolRouter = AgentToolRouter(
      cellGemmaClient: widget.cellGemma,
      commentaryBridge: widget.commentaryBridge,
    );
  }

  void _handoffToGemma4(String prompt) {
    setState(() {
      _pendingAgentPrompt = prompt;
      _selectedIndex = 1; // Switch to Agent Studio
    });
  }

  static const _destinations = [
    (icon: Icons.hub_outlined, selected: Icons.hub, label: 'Modell Központ'),
    (icon: Icons.auto_awesome_outlined, selected: Icons.auto_awesome, label: 'Gemma 4 Ügynök'),
    (icon: Icons.photo_library_outlined, selected: Icons.photo_library, label: 'Fotórendező'),
    (icon: Icons.podcasts_outlined, selected: Icons.podcasts, label: 'Élő Kommentár'),
    (icon: Icons.biotech_outlined, selected: Icons.biotech, label: 'CellGemma Labor'),
  ];

  @override
  Widget build(BuildContext context) {
    final pages = [
      ModelHubScreen(
        edgeAi: widget.edgeAi,
        cellGemma: widget.cellGemma,
        commentaryBridge: widget.commentaryBridge,
      ),
      AgentStudioScreen(
        edgeAi: widget.edgeAi,
        toolRouter: _toolRouter,
        incomingPrompt: _pendingAgentPrompt,
        onIncomingPromptConsumed: () => _pendingAgentPrompt = null,
      ),
      PhotoSorterScreen(edgeAi: widget.edgeAi),
      LiveCommentatorScreen(
        edgeAi: widget.edgeAi,
        commentaryBridge: widget.commentaryBridge,
      ),
      CellGemmaLabScreen(
        client: widget.cellGemma,
        onAskGemma4: _handoffToGemma4,
      ),
    ];

    final wide = MediaQuery.sizeOf(context).width >= 820;

    return Scaffold(
      appBar: AppBar(
        title: const Text('Gemma 4 Edge & CellGemma Lab'),
        backgroundColor: const Color(0xFF0E1529),
        surfaceTintColor: Colors.transparent,
      ),
      body: Row(
        children: [
          if (wide)
            NavigationRail(
              selectedIndex: _selectedIndex,
              extended: MediaQuery.sizeOf(context).width >= 1150,
              backgroundColor: const Color(0xFF0D1426),
              onDestinationSelected: (i) => setState(() => _selectedIndex = i),
              destinations: _destinations
                  .map((d) => NavigationRailDestination(
                        icon: Icon(d.icon),
                        selectedIcon: Icon(d.selected),
                        label: Text(d.label),
                      ))
                  .toList(),
            ),
          Expanded(
            child: IndexedStack(
              index: _selectedIndex,
              children: pages,
            ),
          ),
        ],
      ),
      bottomNavigationBar: wide
          ? null
          : NavigationBar(
              selectedIndex: _selectedIndex,
              onDestinationSelected: (i) => setState(() => _selectedIndex = i),
              destinations: _destinations
                  .map((d) => NavigationDestination(
                        icon: Icon(d.icon),
                        selectedIcon: Icon(d.selected),
                        label: d.label,
                      ))
                  .toList(),
            ),
    );
  }
}
