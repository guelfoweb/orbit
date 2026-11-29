"""Optional browser regression checks. Requires Playwright + local Chrome.

Run against an already running GUI: python3 gui/tests/browser_checks.py URL
All API traffic is intercepted; no model, tools or real sessions are touched.
"""
import asyncio
import json
import sys
from playwright.async_api import async_playwright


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
                            [{'role':'user','content':'NEW MESSAGE'},{'role':'assistant','content':'New answer'}] if operation == 'send' else [])
                await route.fulfill(json={'messages':messages})
            async def status(route):
                await route.fulfill(json={'connected':True,'busy':False,'model':'Test model','context_length':8192,'context_used':0,
                                         'settings':{'tools':'off','think':False},'cumulative_tokens':{}})
            async def chat(route):
                await chat_gate.wait()
                event={'type':'done','content':'New answer','usage':{},'finish_reason':'stop'}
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
                assert await page.locator('.msg.model').inner_text()=='New answer'
            assert not errors,errors
            await page.close()
        page = await browser.new_page(permissions=["clipboard-read", "clipboard-write"])
        path = "attachments/file-report01/Quarterly-review.docx"
        content = f"Summarize the report.\n\nAttached workspace files (relative paths):\n- {path}"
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
        await browser.close()
        print("Browser ownership, attachment paths and backend metadata controls passed")

if __name__=='__main__':asyncio.run(main(sys.argv[1] if len(sys.argv)>1 else 'http://127.0.0.1:8770/'))
