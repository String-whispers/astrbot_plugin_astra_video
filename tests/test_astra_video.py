import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

import httpx
from astrbot.api.event import AstrMessageEvent
from astrbot.api.message_components import Plain, Reply, Video
from astrbot.core.platform.astrbot_message import AstrBotMessage, MessageMember
from astrbot.core.platform.message_type import MessageType
from astrbot.core.platform.platform_metadata import PlatformMetadata
from astrbot.core.platform.sources.qqofficial.qqofficial_platform_adapter import (
    PatchedC2CMessage,
    PatchedGroupMessage,
    QQOfficialPlatformAdapter,
)
from astrbot.core.platform.sources.qqofficial_webhook.qo_webhook_adapter import (
    QQOfficialWebhookPlatformAdapter,
)
from astrbot.core.platform.sources.webchat.webchat_adapter import WebChatAdapter
from astrbot.core.provider.sources.openai_responses_source import (
    ProviderOpenAIResponses,
)
from astrbot.core.star.star_handler import star_handlers_registry
from main import AstraVideo


class TestAstraVideo(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        provider = ProviderOpenAIResponses(
            {"key": ["test"], "model": "gpt-6.3-astra", "type": "openai_responses"},
            {},
        )
        await provider.client.close()
        provider.client = provider.client.with_options(
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(self.api)),
        )
        self.addAsyncCleanup(provider.client.close)
        context = Mock()
        context.get_provider_by_id.return_value = provider
        self.plugin = AstraVideo(context, {"provider_id": "astra"})
        handler = star_handlers_registry.get_handler_by_full_name("main_understand")
        self.command = handler.event_filters[0]
        self.video = Video.fromBase64("dmlkZW8=")
        self.reply = Reply(id=1, chain=[self.video])
        self.paths = []
        self.status = 200
        self.media = {"frames": [{"timestamp_seconds": 1.0}]}

    def api(self, request):
        self.paths.append((request.method, request.url.path))
        if request.url.path == "/v1/files":
            self.assertIn(b"video", request.content)
            self.assertIn(b"user_data", request.content)
            self.assertIn(
                b'name="expires_after[anchor]"\r\n\r\ncreated_at', request.content
            )
            self.assertIn(b'name="expires_after[seconds]"\r\n\r\n3600', request.content)
            return httpx.Response(200, json={"id": "file-test"})
        if request.method == "DELETE":
            return httpx.Response(200, json={"deleted": True, "id": "file-test"})
        self.body = json.loads(request.content)
        return httpx.Response(
            self.status,
            json={
                "status": "completed",
                "output": [
                    {
                        "type": "video_read_call_output",
                        "execution": "server",
                        "call_id": "read",
                        "status": "completed",
                        "output": self.media,
                    },
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "分析结果"}],
                    },
                ],
            },
        )

    async def dispatch(self, text, *parts):
        # AstrBot 在指令过滤前已去掉唤醒前缀。
        message = AstrBotMessage()
        message.type = MessageType.GROUP_MESSAGE
        message.sender = MessageMember("42", "用户")
        message.message = [*parts, Plain(text)]
        event = AstrMessageEvent(
            text, message, PlatformMetadata("aiocqhttp", "", "qq"), "1"
        )
        return await self.dispatch_event(event)

    async def dispatch_event(self, event):
        observer = star_handlers_registry.get_handler_by_full_name(
            "main_remember_qq_video"
        )
        if observer.event_filters[0].filter(event, {}):
            await self.plugin.remember_qq_video(event)
        event.is_at_or_wake_command = True
        if not self.command.filter(event, {}):
            return None
        replies = [
            result.chain[0].text
            async for result in self.plugin.understand(
                event, **event.get_extra("parsed_params")
            )
        ]
        self.assertEqual(len(replies), 1)
        return replies[0]

    async def dispatch_webchat(self, text, *videos):
        adapter = WebChatAdapter({}, {}, asyncio.Queue())
        parts = [{"type": "plain", "text": text}]
        parts.extend({"type": "video", "path": str(path)} for path in videos)
        msg = await adapter.convert_message(("user", "chat", {"message": parts}))
        return await self.dispatch_event(adapter.create_event(msg))

    async def test_webchat_attached_video(self):
        with TemporaryDirectory() as folder:
            video = Path(folder) / "片段.mp4"
            video.write_bytes(b"video")
            self.assertEqual(
                await self.dispatch_webchat("视频理解 提取字幕", video), "分析结果"
            )
            self.assertEqual(self.body["input"][0]["content"][1]["text"], "提取字幕")
            self.assertEqual(await self.dispatch_webchat("视频理解", video), "分析结果")
            self.assertIn("总结", self.body["input"][0]["content"][1]["text"])

    async def test_webchat_requires_one_video_with_command(self):
        self.assertIsNone(await self.dispatch_webchat("你好", "a.mp4"))
        self.assertIn("同一条消息", await self.dispatch_webchat("视频理解"))
        self.assertIn(
            "一个视频", await self.dispatch_webchat("视频理解", "a.mp4", "b.mp4")
        )
        self.assertEqual(self.paths, [])

    async def qq_event(self, *, group=None, bot="qq", **payload):
        if group:
            raw = PatchedGroupMessage(
                None,
                None,
                {
                    "author": {"member_openid": "member"},
                    "group_openid": group,
                    "mentions": [{"id": "bot", "is_you": True}],
                    **payload,
                },
            )
            adapter = QQOfficialWebhookPlatformAdapter
            kind = MessageType.GROUP_MESSAGE
        else:
            raw = PatchedC2CMessage(
                None, None, {"author": {"user_openid": "user"}, **payload}
            )
            adapter = QQOfficialPlatformAdapter
            kind = MessageType.FRIEND_MESSAGE
        msg = await QQOfficialPlatformAdapter._parse_from_qqofficial(raw, kind)
        msg.session_id = group or "user"
        platform = object.__new__(adapter)
        platform.config = {"id": bot}
        platform.client = Mock()
        return platform.create_event(msg)

    @patch("astrbot.core.utils.media_utils.download_file")
    async def test_qq_webhook_quoted_attachment(self, download):
        download.side_effect = lambda url, path: Path(path).write_bytes(b"video")
        event = await self.qq_event(
            group="group",
            id="command",
            content='<qqbot-at-user id="bot"/> 视频理解 只列出时间点',
            message_type=103,
            msg_elements=[
                {
                    "attachments": [
                        {"content_type": "video/mp4", "url": "//cdn.example/clip.mp4"}
                    ]
                }
            ],
        )
        self.assertEqual(await self.dispatch_event(event), "分析结果")
        self.assertEqual(download.await_args.args[0], "https://cdn.example/clip.mp4")
        self.assertEqual(self.body["input"][0]["content"][1]["text"], "只列出时间点")

    @patch("astrbot.core.utils.media_utils.download_file")
    async def test_qq_c2c_index_only(self, download):
        download.side_effect = lambda url, path: Path(path).write_bytes(b"video")
        original = await self.qq_event(
            id="ROBOT1.0_original",
            attachments=[{"content_type": "video/mp4", "url": "cdn.example/clip.mp4"}],
            message_scene={"ext": ["msg_idx=REFIDX_abc=="]},
        )
        self.assertIsNone(await self.dispatch_event(original))
        command = {
            "id": "command",
            "content": "视频理解",
            "message_scene": {"ext": ["ref_msg_idx=REFIDX_abc=="]},
        }
        self.assertIn(
            "未返回",
            await self.dispatch_event(await self.qq_event(bot="other", **command)),
        )
        self.assertIn(
            "未返回",
            await self.dispatch_event(await self.qq_event(group="other", **command)),
        )
        download.assert_not_awaited()
        self.assertEqual(self.paths, [])
        self.assertEqual(
            await self.dispatch_event(await self.qq_event(**command)), "分析结果"
        )
        self.assertEqual(download.await_args.args[0], "https://cdn.example/clip.mp4")

    @patch("astrbot.core.utils.media_utils.download_file")
    async def test_qq_group_uses_quoted_index_not_latest_video(self, download):
        download.side_effect = lambda url, path: Path(path).write_bytes(b"video")
        for index in ("first", "second"):
            video = await self.qq_event(
                group="group",
                id=index,
                message_scene={"ext": [f"msg_idx=REFIDX_{index}"]},
                attachments=[
                    {"content_type": "video/mp4", "url": f"cdn.example/{index}.mp4"}
                ],
            )
            self.assertIsNone(await self.dispatch_event(video))
        command = await self.qq_event(
            group="group",
            id="command",
            content="视频理解",
            message_type=103,
            msg_elements=[{"msg_idx": "REFIDX_first"}],
        )
        self.assertEqual(await self.dispatch_event(command), "分析结果")
        self.assertEqual(download.await_args.args[0], "https://cdn.example/first.mp4")

    async def test_question(self):
        question = "00:03 处的人 说了什么？"
        self.assertEqual(
            await self.dispatch("视频理解 " + question, self.reply), "分析结果"
        )
        self.assertEqual(
            self.paths,
            [
                ("POST", "/v1/files"),
                ("POST", "/v1/responses"),
                ("DELETE", "/v1/files/file-test"),
            ],
        )
        self.assertEqual(self.body["model"], "gpt-6.3-astra")
        self.assertFalse(self.body["store"])
        self.assertEqual(
            self.body["tools"], [{"type": "video_read", "execution": "server"}]
        )
        self.assertEqual(
            self.body["input"][0]["content"],
            [
                {
                    "type": "input_video_reference",
                    "execution": "server",
                    "file_id": "file-test",
                },
                {"type": "input_text", "text": question},
            ],
        )

    async def test_summary(self):
        self.assertEqual(await self.dispatch("视频理解", self.reply), "分析结果")
        self.assertIn("总结", self.body["input"][0]["content"][1]["text"])

    async def test_requires_command_and_quoted_video(self):
        self.assertIsNone(await self.dispatch("这是什么", self.reply))
        self.assertIn("回复", await self.dispatch("视频理解", self.video))
        self.assertIn(
            "引用", await self.dispatch("视频理解", Reply(id=2, chain=[Plain("链接")]))
        )
        self.assertIn("回复", await self.dispatch("视频理解", Reply(id=3)))
        self.assertEqual(self.paths, [])

    async def test_delete_after_api_error(self):
        self.status = 400
        self.assertIn("HTTP 400", await self.dispatch("视频理解", self.reply))
        self.assertEqual(self.paths[-1], ("DELETE", "/v1/files/file-test"))

    async def test_diagnostic_is_not_video_evidence(self):
        self.media = "decode failed"
        self.assertIn("未能确认", await self.dispatch("视频理解", self.reply))
