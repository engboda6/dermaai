import 'dart:io';
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../services/cloudinary_service.dart';
import '../services/model_service.dart';
import '../services/firestore_service.dart';
import '../services/auth_service.dart';
import '../theme/app_colors.dart';
import 'results_screen.dart';
import '../widgets/gradient_button.dart';

class PreviewScreen extends StatefulWidget {
  final File imageFile;

  const PreviewScreen({super.key, required this.imageFile});

  @override
  State<PreviewScreen> createState() => _PreviewScreenState();
}

class _PreviewScreenState extends State<PreviewScreen> {
  bool _isProcessing = false;
  String? _errorMessage;

  Future<void> _analyzeImage() async {
    setState(() {
      _isProcessing = true;
      _errorMessage = null;
    });

    try {
      // 1) تشغيل موديل التصفية + الموديل الرئيسي (لو الصورة جلد فعلاً)
      final modelService = context.read<ModelService>();
      final result = modelService.predict(widget.imageFile);

      final isSkin = result['is_skin'] as bool;

      if (!isSkin) {
        // الصورة مش جلد أصلاً — نوقف هون، ما منرفع ولا منحلل
        setState(() {
          _errorMessage =
          'الصورة يلي اخترتها ما بتبين إنها منطقة جلد واضحة. '
              'حاول تصوّر المنطقة المصابة مباشرة وبإضاءة كويسة.';
        });
        return;
      }

      final topPredictions =
      result['top_predictions'] as List<Map<String, dynamic>>;
      final severity = result['severity'] as String;

      // 2) رفع الصورة لـ Cloudinary
      final imageUrl = await CloudinaryService.uploadImage(widget.imageFile);

      // 3) حفظ التحليل بـ Firestore
      final userId = context.read<AuthService>().currentUser?.uid;
      if (userId != null) {
        final firestoreService = context.read<FirestoreService>();
        await firestoreService.saveAnalysis(
          userId: userId,
          imageUrl: imageUrl,
          topPredictions: topPredictions,
          severity: severity,
        );
      }

      // 4) الانتقال لشاشة النتائج
      if (mounted) {
        Navigator.pushReplacement(
          context,
          MaterialPageRoute(
            builder: (_) => ResultsScreen(
              topPredictions: topPredictions,
              severity: severity,
            ),
          ),
        );
      }
    } catch (e) {
      setState(() {
        _errorMessage = 'صار خطأ أثناء التحليل، حاول مرة تانية';
      });
    } finally {
      if (mounted) setState(() => _isProcessing = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('معاينة الصورة')),
      body: SafeArea(
        child: Column(
          children: [
            Expanded(
              child: Padding(
                padding: const EdgeInsets.all(16.0),
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(16),
                  child: Image.file(
                    widget.imageFile,
                    fit: BoxFit.contain,
                    width: double.infinity,
                  ),
                ),
              ),
            ),

            if (_errorMessage != null)
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 16),
                child: Text(
                  _errorMessage!,
                  textAlign: TextAlign.center,
                  style: const TextStyle(color: AppColors.danger),
                ),
              ),

            Padding(
              padding: const EdgeInsets.all(16.0),
              child: Row(
                children: [
                  Expanded(
                    child: OutlinedButton(
                      onPressed:
                      _isProcessing ? null : () => Navigator.pop(context),
                      child: const Text('إعادة الالتقاط'),
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: GradientButton(
                      label: 'تحليل',
                      onPressed: _analyzeImage,
                      isLoading: _isProcessing,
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