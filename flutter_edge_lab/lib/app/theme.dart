import 'package:flutter/material.dart';

ThemeData buildEdgeLabTheme() {
  const seed = Color(0xFF2DD4BF);
  const bg = Color(0xFF0A0F1E);
  const surface = Color(0xFF121A30);
  const surfaceHigh = Color(0xFF1A2542);

  final scheme = ColorScheme.fromSeed(
    seedColor: seed,
    brightness: Brightness.dark,
    surface: surface,
  ).copyWith(
    primary: const Color(0xFF2DD4BF),
    secondary: const Color(0xFF38BDF8),
    tertiary: const Color(0xFFA78BFA),
    error: const Color(0xFFFB7185),
    surface: surface,
    surfaceContainerHighest: surfaceHigh,
  );

  return ThemeData(
    useMaterial3: true,
    brightness: Brightness.dark,
    colorScheme: scheme,
    scaffoldBackgroundColor: bg,
    cardTheme: CardThemeData(
      color: surface,
      elevation: 0,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(14),
        side: const BorderSide(color: Color(0xFF243154)),
      ),
    ),
    inputDecorationTheme: InputDecorationTheme(
      filled: true,
      fillColor: const Color(0xFF0D1426),
      border: OutlineInputBorder(
        borderRadius: BorderRadius.circular(10),
        borderSide: const BorderSide(color: Color(0xFF243154)),
      ),
      enabledBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(10),
        borderSide: const BorderSide(color: Color(0xFF243154)),
      ),
      focusedBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(10),
        borderSide: const BorderSide(color: Color(0xFF2DD4BF), width: 1.5),
      ),
    ),
    chipTheme: ChipThemeData(
      backgroundColor: surfaceHigh,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(999)),
    ),
  );
}
