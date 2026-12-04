import 'package:flutter/material.dart';

import '../services/chatbot_service.dart';
import '../theme/app_colors.dart';

class ChatMessage {
  final String text;
  final bool isUser;

  ChatMessage({required this.text, required this.isUser});
}

class AssistantScreen extends StatefulWidget {
  const AssistantScreen({super.key});

  @override
  State<AssistantScreen> createState() => _AssistantScreenState();
}

class _AssistantScreenState extends State<AssistantScreen> {
  final _messageController = TextEditingController();
  final _scrollController = ScrollController();
  bool _isSending = false;

  final List<ChatMessage> _messages = [
    ChatMessage(
      text:
      'أهلاً! أنا مساعد DermaAI. اضغط على أحد الأسئلة الجاهزة تحت، '
          'أو اكتب سؤالك مباشرة — بالعربي أو بالإنجليزي.\n\n'
          'تذكير: أنا بس بقدّم معلومات عامة، مش بديل عن استشارة طبيب.',
      isUser: false,
    ),
  ];

  void _scrollToBottom() {
    Future.delayed(const Duration(milliseconds: 100), () {
      if (_scrollController.hasClients) {
        _scrollController.animateTo(
          _scrollController.position.maxScrollExtent,
          duration: const Duration(milliseconds: 300),
          curve: Curves.easeOut,
        );
      }
    });
  }

  Future<void> _sendMessage([String? presetQuestion]) async {
    final text = presetQuestion ?? _messageController.text.trim();
    if (text.isEmpty || _isSending) return;

    setState(() {
      _messages.add(ChatMessage(text: text, isUser: true));
      _isSending = true;
    });

    _messageController.clear();
    _scrollToBottom();

    final history = _messages
        .map((message) => {
              'isUser': message.isUser,
              'text': message.text,
            })
        .toList();

    final answer = await ChatbotService.getAiResponse(
      text,
      history: history,
    );

    if (!mounted) return;

    setState(() {
      _messages.add(ChatMessage(text: answer, isUser: false));
      _isSending = false;
    });

    _scrollToBottom();
  }

  /// بيبني نص فيه أجزاء **عريضة** (بين نجمتين) كـ RichText منسّق
  Widget _buildFormattedText(String text, {required bool isUser}) {
    final baseStyle = TextStyle(
      color: isUser ? Colors.white : AppColors.textPrimary,
      fontSize: 14.5,
      height: 1.5,
    );
    final boldStyle = baseStyle.copyWith(fontWeight: FontWeight.bold);

    final spans = <TextSpan>[];
    final parts = text.split('**');

    for (int i = 0; i < parts.length; i++) {
      // الأجزاء بفهرس فردي (1، 3، 5...) هي يلي كانت بين نجمتين
      final isBold = i % 2 == 1;
      spans.add(
        TextSpan(
          text: parts[i],
          style: isBold ? boldStyle : baseStyle,
        ),
      );
    }

    return RichText(text: TextSpan(children: spans));
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('المساعد')),
      body: Column(
        children: [
          Expanded(
            child: ListView.builder(
              controller: _scrollController,
              padding: const EdgeInsets.all(16),
              itemCount: _messages.length + (_isSending ? 1 : 0),
              itemBuilder: (context, index) {
                if (index == _messages.length) {
                  return Align(
                    alignment: Alignment.centerLeft,
                    child: Container(
                      margin: const EdgeInsets.only(bottom: 12),
                      padding: const EdgeInsets.symmetric(
                        horizontal: 16,
                        vertical: 14,
                      ),
                      decoration: BoxDecoration(
                        color: AppColors.surface,
                        border: Border.all(color: AppColors.border),
                        borderRadius: BorderRadius.circular(14),
                      ),
                      child: const SizedBox(
                        height: 18,
                        width: 18,
                        child: CircularProgressIndicator(strokeWidth: 2),
                      ),
                    ),
                  );
                }

                final message = _messages[index];
                return Align(
                  alignment: message.isUser
                      ? Alignment.centerRight
                      : Alignment.centerLeft,
                  child: Container(
                    margin: const EdgeInsets.only(bottom: 12),
                    padding: const EdgeInsets.symmetric(
                      horizontal: 14,
                      vertical: 10,
                    ),
                    constraints: BoxConstraints(
                      maxWidth: MediaQuery.of(context).size.width * 0.8,
                    ),
                    decoration: BoxDecoration(
                      color: message.isUser
                          ? Theme.of(context).colorScheme.primary
                          : AppColors.surface,
                      border: message.isUser
                          ? null
                          : Border.all(color: AppColors.border),
                      borderRadius: BorderRadius.circular(14),
                    ),
                    child: _buildFormattedText(
                      message.text,
                      isUser: message.isUser,
                    ),
                  ),
                );
              },
            ),
          ),

          // شريط الأسئلة الجاهزة القابلة للضغط
          SizedBox(
            height: 44,
            child: ListView.separated(
              scrollDirection: Axis.horizontal,
              padding: const EdgeInsets.symmetric(horizontal: 12),
              itemCount: ChatbotService.suggestedQuestions.length,
              separatorBuilder: (_, _) => const SizedBox(width: 8),
              itemBuilder: (context, index) {
                final suggested = ChatbotService.suggestedQuestions[index];
                return ActionChip(
                  label: Text(suggested.question),
                  onPressed: () => _sendMessage(suggested.question),
                );
              },
            ),
          ),

          SafeArea(
            child: Padding(
              padding: const EdgeInsets.all(12.0),
              child: Row(
                children: [
                  Expanded(
                    child: TextField(
                      controller: _messageController,
                      decoration: const InputDecoration(
                        hintText: 'اكتب سؤالك هون... عربي أو إنجليزي',
                      ),
                      onSubmitted: (_) => _sendMessage(),
                    ),
                  ),
                  const SizedBox(width: 8),
                  IconButton.filled(
                    onPressed: _isSending ? null : () => _sendMessage(),
                    icon: const Icon(Icons.send),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  @override
  void dispose() {
    _messageController.dispose();
    _scrollController.dispose();
    super.dispose();
  }
}