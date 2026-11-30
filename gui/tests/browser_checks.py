"""Optional browser regression checks. Requires Playwright + local Chrome.

Run against an already running GUI: python3 gui/tests/browser_checks.py URL
All API traffic is intercepted; no model, tools or real sessions are touched.
"""
import asyncio
import json
import sys
from playwright.async_api import async_playwright, expect


LONG_REPLY = (
    "I can help with questions, writing, research, and code. "
    "I can explain a concept, review an example, or help break down a larger task. "
    "What would you like to work on today?"
)


async def assert_reply_wraps(page):
    reply = page.locator(".msg.model p")
    assert await reply.inner_text() == LONG_REPLY
    assert await reply.evaluate("""paragraph => {
        const range = document.createRange();
        range.selectNodeContents(paragraph);
        const bounds = paragraph.getBoundingClientRect();
        const lines = [...range.getClientRects()];
        return lines.length > 1 && lines.every(line =>
            line.left >= bounds.left - 1 && line.right <= bounds.right + 1
        );
    }""")


async def check_tool_selection(browser, url):
    page = await browser.new_page()
    settings = {"tools": "off", "think": False, "selected_tools": []}
    saves = []
    uploads = []
    tool_choices = {
        "exec_shell_full_command": "Terminal commands",
        "fetch_url": "Read web pages from a URL",
        "system_info": "Read system information",
        "web_search": "Web search",
        "read_file": "Read workspace files",
    }

    def status():
        return {"connected": True, "busy": False, "settings": settings, "tool_choices": tool_choices}

    async def save(route):
        settings.update(route.request.post_data_json)
        saves.append(settings.copy())
        await route.fulfill(json=status())

    async def upload(route):
        uploads.append(route.request)
        await route.fulfill(status=403, json={"error": "Test fixture refused upload."})

    await page.route("**/api/status", lambda route: route.fulfill(json=status()))
    await page.route("**/api/settings", save)
    await page.route("**/api/attachments", upload)
    await page.route("**/api/history", lambda route: route.fulfill(json={"messages": []}))
    await page.goto(url, wait_until="domcontentloaded")
    await expect(page.locator("#conn-badge")).to_have_text("Connected")
    tools = page.get_by_label("Tools", exact=True)
    attachment = page.get_by_role("button", name="Attach files", exact=True)
    web = page.get_by_role("button", name="Draft a web search", exact=True)
    await expect(tools).to_have_value("off")
    for selector in ("#attach-btn", "#web-btn", "#document-action", "#research-action"):
        await expect(page.locator(selector)).to_be_hidden()
    await page.locator("#file-input").set_input_files({
        "name": "notes.txt", "mimeType": "text/plain", "buffer": b"Test fixture.",
    })
    assert uploads == []

    await tools.select_option("custom")
    await expect(page.get_by_role("dialog", name="Choose tools")).to_be_visible()
    for box in await page.get_by_role("dialog").get_by_role("checkbox").all():
        await box.uncheck()
    apply = page.get_by_role("button", name="Use selected tools")
    await apply.click()
    await expect(page.get_by_role("status").filter(has_text="Select at least one tool")).to_be_visible()
    assert not saves
    await page.get_by_role("checkbox", name="Read system information").check()
    await apply.click()
    await expect(tools).to_have_value("custom")
    assert saves[-1]["selected_tools"] == ["system_info"]
    await expect(attachment).to_be_hidden()
    await expect(web).to_be_hidden()

    await tools.select_option("off")
    await expect(tools).to_be_enabled()
    assert saves[-1]["tools"] == "off" and saves[-1]["selected_tools"] == ["system_info"]
    await page.reload(wait_until="domcontentloaded")
    await expect(tools).to_have_value("off")
    await tools.select_option("custom")
    await expect(page.get_by_role("checkbox", name="Read system information")).to_be_checked()
    await page.get_by_role("checkbox", name="Read system information").uncheck()
    await expect(page.get_by_role("checkbox", name="Terminal commands")).not_to_be_checked()
    await page.get_by_role("checkbox", name="Web search", exact=True).check()
    await apply.click()
    await expect(web).to_be_visible()
    await expect(attachment).to_be_hidden()
    saved_count = len(saves)
    await web.click()
    await expect(page.locator("#prompt")).to_have_value("Search the web for ")
    assert len(saves) == saved_count
    assert saves[-1]["tools"] == "custom"
    assert saves[-1]["selected_tools"] == ["web_search"]

    await page.get_by_role("button", name="Configure tools").click()
    await page.get_by_role("checkbox", name="Web search", exact=True).uncheck()
    await page.get_by_role("checkbox", name="Read workspace files").check()
    await apply.click()
    await expect(attachment).to_be_visible()
    await expect(web).to_be_hidden()
    assert saves[-1]["selected_tools"] == ["read_file"]
    await page.close()


async def main(url):
    async with async_playwright() as p:
        browser=await p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--no-sandbox'])
        for operation in ('send','new-chat'):
            page=await browser.new_page(viewport={'width':1000,'height':800})
            history_gate=asyncio.Event();history_started=asyncio.Event();chat_gate=asyncio.Event()
            errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
            history_calls = 0
            async def history(route):
                nonlocal history_calls
                history_calls += 1
                first = history_calls == 1
                history_started.set();await history_gate.wait()
                messages = ([{'role':'user','content':'OLD CONVERSATION'}] if first else
                            [{'role':'user','content':'NEW MESSAGE'},{'role':'assistant','content':LONG_REPLY}] if operation == 'send' else [])
                await route.fulfill(json={'messages':messages})
            async def status(route):
                await route.fulfill(json={'connected':True,'busy':False,'model':'Test model','context_length':8192,'context_used':0,
                                         'settings':{'tools':'off','think':False},'cumulative_tokens':{}})
            async def chat(route):
                await chat_gate.wait()
                event={'type':'done','content':LONG_REPLY,'usage':{},'finish_reason':'stop'}
                await route.fulfill(content_type='text/event-stream',body='data: '+json.dumps(event)+'\n\n')
            await page.route('**/api/status',status)
            await page.route('**/api/history',history)
            await page.route('**/api/chat',chat)
            await page.route('**/api/session/new',lambda route:route.fulfill(json={'ok':True}))
            await page.goto(url,wait_until='domcontentloaded')
            await history_started.wait()
            if operation=='send':
                await page.locator('#prompt').fill('NEW MESSAGE')
                await page.get_by_role('button',name='Send message',exact=True).click()
                await page.locator('.msg.user').wait_for()
            else:
                await page.get_by_role('button',name='New chat',exact=True).click()
            history_gate.set()
            await page.wait_for_timeout(150)
            assert await page.get_by_text('OLD CONVERSATION',exact=True).count()==0
            if operation=='send':
                assert await page.locator('.msg.user').inner_text()=='NEW MESSAGE'
                chat_gate.set()
                await page.locator('.copy-btn').wait_for()
                await assert_reply_wraps(page)
            assert not errors,errors
            await page.close()
        for width in (1440, 375):
            page = await browser.new_page(viewport={"width": width, "height": 800}, color_scheme="dark")
            await page.route("**/api/status", lambda route: route.fulfill(json={
                "connected": True, "busy": False, "settings": {"tools": "off", "think": False},
            }))
            await page.route("**/api/history", lambda route: route.fulfill(json={
                "messages": [{"role": "assistant", "content": LONG_REPLY}],
            }))
            await page.goto(url, wait_until="domcontentloaded")
            await assert_reply_wraps(page)
            assert await page.locator("#model-badge").evaluate(
                "element => getComputedStyle(element).textOverflow === 'ellipsis'"
            )
            await page.close()

        page = await browser.new_page(permissions=["clipboard-read", "clipboard-write"])
        path = "attachments/file-report01/Quarterly-review.docx"
        content = f"Summarize the report.\n\nAttached workspace files (relative paths):\n- {path}"
        await page.route("**/api/status", lambda route: route.fulfill(json={
            "connected": True, "busy": False, "settings": {"tools": "off", "think": False},
        }))
        await page.route("**/api/history", lambda route: route.fulfill(json={
            "messages": [{"role": "user", "content": content}],
        }))
        await page.goto(url, wait_until="domcontentloaded")
        file_button = page.get_by_role("button", name="Copy path for Quarterly-review.docx")
        await file_button.click()
        assert await page.evaluate("navigator.clipboard.readText()") == path
        assert await page.locator(".msg.user").inner_text() == "Summarize the report.\nQuarterly-review.docx"
        await page.close()

        page = await browser.new_page()
        await page.route("**/api/status", lambda route: route.fulfill(json={
            "connected": True, "busy": False, "model": "Test model", "model_id": "test",
            "acceleration": {"active": "unexpected device"}, "context_length": "<em>unknown</em>",
            "context_used": 128, "settings": {"tools": "on", "think": False}, "cumulative_tokens": {},
        }))
        await page.route("**/api/models", lambda route: route.fulfill(json={
            "can_switch": True, "models": [{"model_id": "test", "model": "Test model",
                                            "available": True, "verified": True, "backend_ready": True}],
        }))
        await page.goto(url, wait_until="domcontentloaded")
        await page.get_by_text("Connected", exact=True).wait_for()
        assert await page.locator("#status-context").inner_text() == ""
        await page.get_by_role("button", name="Models", exact=True).click()
        assert await page.locator(".model-select").get_attribute("data-active-device") == ""
        await check_tool_selection(browser, url)
        await browser.close()
        print("Browser tool selection, reply wrapping, ownership, attachments and model controls passed")

if __name__=='__main__':asyncio.run(main(sys.argv[1] if len(sys.argv)>1 else 'http://127.0.0.1:8770/'))
