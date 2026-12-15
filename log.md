v0.12.5 - building the best AI user interface.

https://github.com/open-webui/open-webui

INFO:     Started server process [116464]
INFO:     Waiting for application startup.
2026-11-02 19:02:33.717 | INFO     | open_webui.utils.logger:start_logger:225 - GLOBAL_LOG_LEVEL: INFO
2026-11-02 19:02:33.811 | INFO     | open_webui.main:lifespan:411 - Installing external dependencies of functions and tools...
2026-11-02 19:02:33.825 | INFO     | open_webui.utils.plugin:install_frontmatter_requirements:462 - No requirements found in frontmatter.
2026-11-02 19:02:33.829 | INFO     | open_webui.utils.automations:scheduler_worker_loop:80 - Scheduler worker started (timer poll interval: 1s, scheduler poll interval: 10s)
2026-11-02 19:02:33.837 | INFO     | open_webui.main:lifespan:482 - Initializing tool servers...
2026-11-02 19:02:33.854 | INFO     | open_webui.main:lifespan:485 - Initialized 1 tool server(s)
2026-11-02 19:02:34.127 | INFO     | open_webui.main:lifespan:491 - Initialized 1 terminal server(s)
2026-11-02 19:02:34.454 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:61145 - "GET /api/version HTTP/1.1" 200
2026-11-02 19:02:34.506 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:62841 - "GET /api/tasks/chat/a7698467-b171-49c2-a4ca-6a0dddc0af8c HTTP/1.1" 200
2026-11-02 19:02:34.551 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:60055 - "GET /api/v1/channels/ HTTP/1.1" 200
2026-11-02 19:02:34.599 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:55603 - "GET /api/v1/chats/pinned HTTP/1.1" 200
2026-11-02 19:02:34.852 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:51929 - "GET /api/v1/chats/?page=1 HTTP/1.1" 200
2026-11-02 19:02:34.923 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:51929 - "GET /api/v1/folders/ HTTP/1.1" 200
2026-11-02 19:02:34.926 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:55603 - "GET /api/v1/folders/shared HTTP/1.1" 200
2026-11-02 19:02:38.878 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:55603 - "GET /api/version HTTP/1.1" 200
2026-11-02 19:02:38.906 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:62841 - "GET /api/v1/chats/pinned HTTP/1.1" 200
2026-11-02 19:02:38.934 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:51929 - "GET /api/v1/channels/ HTTP/1.1" 200
2026-11-02 19:02:38.963 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:60055 - "GET /api/v1/chats/?page=1 HTTP/1.1" 200
2026-11-02 19:02:39.021 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:60055 - "GET /api/v1/folders/ HTTP/1.1" 200
2026-11-02 19:02:39.022 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:51929 - "GET /api/v1/folders/shared HTTP/1.1" 200
2026-11-02 19:02:46.074 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:57235 - "GET /_app/version.json HTTP/1.1" 200
2026-11-02 19:02:47.132 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:57235 - "GET /_app/version.json HTTP/1.1" 200
2026-11-02 19:02:48.449 | INFO     | open_webui.routers.openai:get_all_models:716 - get_all_models()
2026-11-02 19:02:48.450 | INFO     | open_webui.routers.ollama:get_all_models:384 - get_all_models()
2026-11-02 19:02:48.455 | INFO     | open_webui.utils.session_pool:get_session:77 - Created shared aiohttp session pool (limit=unlimited, per_host=unlimited, dns_ttl=300)
2026-11-02 19:02:48.514 | ERROR    | open_webui.routers.openai:send_get_request:116 - Connection error: Cannot connect to host 127.0.0.1:9099 ssl:default [Connect call failed ('127.0.0.1', 9099)]
2026-11-02 19:02:48.515 | ERROR    | open_webui.routers.openai:send_get_request:116 - Connection error: Cannot connect to host 192.168.3.122:8069 ssl:default [Connect call failed ('192.168.3.122', 8069)]
2026-11-02 19:02:48.515 | ERROR    | open_webui.routers.openai:send_get_request:116 - Connection error: Cannot connect to host 192.168.3.17:8081 ssl:default [Connect call failed ('192.168.3.17', 8081)]
2026-11-02 19:02:48.523 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 127.0.0.1:48568 - "GET /v1/models HTTP/1.1" 200
2026-11-02 19:02:48.525 | ERROR    | open_webui.routers.openai:send_get_request:116 - Connection error: 200, message='Attempt to decode JSON with unexpected mimetype: text/html; charset=utf-8', url='http://localhost:8080/v1/models'
2026-11-02 19:02:49.381 | INFO     | open_webui.utils.plugin:install_frontmatter_requirements:462 - No requirements found in frontmatter.
2026-11-02 19:02:49.384 | INFO     | open_webui.utils.plugin:load_function_module_by_id:294 - Loaded module: function_context_clip_filter_71c0b6911eb34d35ba7a03346ca8bf85
2026-11-02 19:02:49.385 | INFO     | open_webui.utils.plugin:install_frontmatter_requirements:462 - No requirements found in frontmatter.
2026-11-02 19:02:49.404 | INFO     | open_webui.utils.plugin:load_function_module_by_id:294 - Loaded module: function_raxiv_graphrag_9fb5e89adda444ebb6fa96f4146f7a85
2026-11-02 19:02:49.405 | INFO     | open_webui.utils.plugin:install_frontmatter_requirements:462 - No requirements found in frontmatter.
2026-11-02 19:02:49.409 | INFO     | open_webui.utils.plugin:load_function_module_by_id:294 - Loaded module: function_run_code_a0572d5ab94f4d27b565eaeb0dd9228f
2026-11-02 19:02:49.409 | INFO     | open_webui.utils.plugin:install_frontmatter_requirements:462 - No requirements found in frontmatter.
2026-11-02 19:02:49.589 | INFO     | open_webui.utils.plugin:load_function_module_by_id:294 - Loaded module: function_local_pgvector_multimodal_rag_filter_8c4e9a112db043f18f32d64292e0cca5
2026-11-02 19:02:49.692 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:52126 - "GET /api/v1/chats/pinned HTTP/1.1" 200
2026-11-02 19:02:49.695 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:57235 - "POST /api/chat/completions HTTP/1.1" 200
2026-11-02 19:02:49.764 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:57235 - "GET /api/v1/chats/pinned HTTP/1.1" 200
2026-11-02 19:02:49.794 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:63812 - "GET /api/v1/chats/?page=1 HTTP/1.1" 200
Filter PGVector/Ollama Query Error: Failed to connect to Ollama. Please check that Ollama is downloaded, running and accessible. https://ollama.com/download
2026-11-02 19:02:49.971 | INFO     | function_raxiv_graphrag_9fb5e89adda444ebb6fa96f4146f7a85:inlet:758 - ArXiv AGE graph retrieval started: http://192.168.3.122:8780/agent
2026-11-02 19:02:50.038 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:52126 - "GET /api/v1/folders/shared HTTP/1.1" 200
2026-11-02 19:02:50.039 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:63812 - "GET /api/v1/folders/ HTTP/1.1" 200
2026-11-02 19:02:50.048 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:57235 - "GET /api/v1/chats/?page=1 HTTP/1.1" 200
2026-11-02 19:02:50.409 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:57235 - "GET /api/v1/folders/ HTTP/1.1" 200
2026-11-02 19:02:50.411 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:52126 - "GET /api/v1/folders/shared HTTP/1.1" 200
2026-11-02 19:03:46.051 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:51223 - "GET /_app/version.json HTTP/1.1" 200
2026-11-02 19:04:45.866 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:56720 - "GET /_app/version.json HTTP/1.1" 200
2026-11-02 19:04:46.050 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:56720 - "GET /_app/version.json HTTP/1.1" 200
2026-11-02 19:04:58.800 | INFO     | httpx._client:_send_single_request:1740 - HTTP Request: POST http://192.168.3.122:8780/agent "HTTP/1.1 200 OK"
2026-11-02 19:04:58.805 | INFO     | function_raxiv_graphrag_9fb5e89adda444ebb6fa96f4146f7a85:inlet:976 - Retrieved 38 evidence sections from 31 arXiv papers in 128.8s.
2026-11-02 19:05:20.164 | ERROR    | open_webui.tools.builtin:search_chats:1718 - search_chats error: (sqlite3.OperationalError) user-defined function raised exception
[SQL: SELECT chat.id, chat.title, chat.updated_at, chat.created_at, chat.last_read_at, chat.archived
FROM chat
WHERE chat.user_id = ? AND JSON_EXTRACT(chat.meta, ?) IS NOT 1 AND chat.archived = 0 AND (lower(chat.title) LIKE lower(?) OR
        (
            EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.history.messages') AS history_message
                WHERE LOWER(CASE WHEN history_message.type = 'object'
                    THEN history_message.value->>'content' END) LIKE '%' || ? || '%'
            )
            OR EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.messages') AS legacy_message
                WHERE LOWER(CASE WHEN legacy_message.type = 'object'
                    THEN legacy_message.value->>'content' END) LIKE '%' || ? || '%'
            )
        )
         OR (lower(chat.title) LIKE lower(?) OR
        (
            EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.history.messages') AS history_message
                WHERE LOWER(CASE WHEN history_message.type = 'object'
                    THEN history_message.value->>'content' END) LIKE '%' || ? || '%'
            )
            OR EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.messages') AS legacy_message
                WHERE LOWER(CASE WHEN legacy_message.type = 'object'
                    THEN legacy_message.value->>'content' END) LIKE '%' || ? || '%'
            )
        )
        ) AND (lower(chat.title) LIKE lower(?) OR
        (
            EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.history.messages') AS history_message
                WHERE LOWER(CASE WHEN history_message.type = 'object'
                    THEN history_message.value->>'content' END) LIKE '%' || ? || '%'
            )
            OR EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.messages') AS legacy_message
                WHERE LOWER(CASE WHEN legacy_message.type = 'object'
                    THEN legacy_message.value->>'content' END) LIKE '%' || ? || '%'
            )
        )
        ) AND (lower(chat.title) LIKE lower(?) OR
        (
            EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.history.messages') AS history_message
                WHERE LOWER(CASE WHEN history_message.type = 'object'
                    THEN history_message.value->>'content' END) LIKE '%' || ? || '%'
            )
            OR EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.messages') AS legacy_message
                WHERE LOWER(CASE WHEN legacy_message.type = 'object'
                    THEN legacy_message.value->>'content' END) LIKE '%' || ? || '%'
            )
        )
        ) AND (lower(chat.title) LIKE lower(?) OR
        (
            EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.history.messages') AS history_message
                WHERE LOWER(CASE WHEN history_message.type = 'object'
                    THEN history_message.value->>'content' END) LIKE '%' || ? || '%'
            )
            OR EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.messages') AS legacy_message
                WHERE LOWER(CASE WHEN legacy_message.type = 'object'
                    THEN legacy_message.value->>'content' END) LIKE '%' || ? || '%'
            )
        )
        ) AND (lower(chat.title) LIKE lower(?) OR
        (
            EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.history.messages') AS history_message
                WHERE LOWER(CASE WHEN history_message.type = 'object'
                    THEN history_message.value->>'content' END) LIKE '%' || ? || '%'
            )
            OR EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.messages') AS legacy_message
                WHERE LOWER(CASE WHEN legacy_message.type = 'object'
                    THEN legacy_message.value->>'content' END) LIKE '%' || ? || '%'
            )
        )
        )) ORDER BY CASE WHEN (lower(chat.title) LIKE lower(?) OR
        (
            EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.history.messages') AS history_message
                WHERE LOWER(CASE WHEN history_message.type = 'object'
                    THEN history_message.value->>'content' END) LIKE '%' || ? || '%'
            )
            OR EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.messages') AS legacy_message
                WHERE LOWER(CASE WHEN legacy_message.type = 'object'
                    THEN legacy_message.value->>'content' END) LIKE '%' || ? || '%'
            )
        )
        ) THEN ? ELSE ? END, chat.updated_at DESC, chat.id
 LIMIT ? OFFSET ?]
[parameters: ('0b7dec3a-1679-46f4-b892-83f17a79e481', '$."internal"', '%context graph methods survey knowledge graph%', 'context graph methods survey knowledge graph', 'context graph methods survey knowledge graph', '%context%', 'context', 'context', '%graph%', 'graph', 'graph', '%methods%', 'methods', 'methods', '%survey%', 'survey', 'survey', '%knowledge%', 'knowledge', 'knowledge', '%context graph methods survey knowledge graph%', 'context graph methods survey knowledge graph', 'context graph methods survey knowledge graph', 0, 1, 15, 0)]
(Background on this error at: https://sqlalche.me/e/20/e3q8)
Traceback (most recent call last):
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/engine/base.py", line 1969, in _exec_single_context
    self.dialect.do_execute(
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/engine/default.py", line 952, in do_execute
    cursor.execute(statement, parameters)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/dialects/sqlite/aiosqlite.py", line 183, in execute
    self._adapt_connection._handle_exception(error)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/dialects/sqlite/aiosqlite.py", line 343, in _handle_exception
    raise error
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/dialects/sqlite/aiosqlite.py", line 165, in execute
    self.await_(_cursor.execute(operation, parameters))
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/util/_concurrency_py3k.py", line 132, in await_only
    return current.parent.switch(awaitable)  # type: ignore[no-any-return,attr-defined] # noqa: E501
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/util/_concurrency_py3k.py", line 196, in greenlet_spawn
    value = await result
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/aiosqlite/cursor.py", line 40, in execute
    await self._execute(self._cursor.execute, sql, parameters)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/aiosqlite/cursor.py", line 32, in _execute
    return await self._conn._execute(fn, *args, **kwargs)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/aiosqlite/core.py", line 160, in _execute
    return await future
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/aiosqlite/core.py", line 63, in _connection_worker_thread
    result = function()
sqlite3.OperationalError: user-defined function raised exception

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "/root/miniconda3/envs/open-webui/bin/open-webui", line 8, in <module>
    sys.exit(app())
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/typer/main.py", line 1135, in __call__
    return get_command(self)(*args, **kwargs)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/click/core.py", line 1485, in __call__
    return self.main(*args, **kwargs)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/typer/core.py", line 795, in main
    return _main(
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/typer/core.py", line 188, in _main
    rv = self.invoke(ctx)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/click/core.py", line 1873, in invoke
    return _process_result(sub_ctx.command.invoke(sub_ctx))
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/click/core.py", line 1269, in invoke
    return ctx.invoke(self.callback, **ctx.params)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/click/core.py", line 824, in invoke
    return callback(*args, **kwargs)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/typer/main.py", line 1514, in wrapper
    return callback(**use_params)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/open_webui/__init__.py", line 86, in serve
    uvicorn.run(
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/uvicorn/main.py", line 632, in run
    server.run()
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/uvicorn/server.py", line 86, in run
    return asyncio_run(self.serve(sockets=sockets), loop_factory=self.config.get_loop_factory())
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/uvicorn/_compat.py", line 30, in asyncio_run
    return runner.run(main)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/asyncio/runners.py", line 118, in run
    return self._loop.run_until_complete(task)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/open_webui/main.py", line 1694, in process_chat
    return await process_chat_response(response, ctx)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/open_webui/utils/middleware.py", line 6552, in process_chat_response
    return await streaming_chat_response_handler(response, ctx)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/open_webui/utils/middleware.py", line 6439, in streaming_chat_response_handler
    return await response_handler(response, events)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/open_webui/utils/middleware.py", line 5771, in response_handler
    tool_results[tool_call['call_id']] = await execute_tool_call(
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/open_webui/utils/middleware.py", line 3178, in execute_tool_call
    result = await function(**params)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/open_webui/utils/tools.py", line 315, in new_function
    return await partial_func(*args, **coerce_kwargs(kwargs))
> File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/open_webui/tools/builtin.py", line 1673, in search_chats
    chats = await Chats.get_chats_by_user_id_and_search_text(
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/open_webui/models/chats.py", line 2400, in get_chats_by_user_id_and_search_text
    result = await session.execute(stmt)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/ext/asyncio/session.py", line 448, in execute
    result = await greenlet_spawn(
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/util/_concurrency_py3k.py", line 201, in greenlet_spawn
    result = context.throw(*sys.exc_info())
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/orm/session.py", line 2372, in execute
    return self._execute_internal(
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/orm/session.py", line 2270, in _execute_internal
    result: Result[Any] = compile_state_cls.orm_execute_statement(
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/orm/context.py", line 306, in orm_execute_statement
    result = conn.execute(
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/engine/base.py", line 1421, in execute
    return meth(
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/sql/elements.py", line 526, in _execute_on_connection
    return connection._execute_clauseelement(
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/engine/base.py", line 1643, in _execute_clauseelement
    ret = self._execute_context(
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/engine/base.py", line 1848, in _execute_context
    return self._exec_single_context(
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/engine/base.py", line 1988, in _exec_single_context
    self._handle_dbapi_exception(
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/engine/base.py", line 2365, in _handle_dbapi_exception
    raise sqlalchemy_exception.with_traceback(exc_info[2]) from e
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/engine/base.py", line 1969, in _exec_single_context
    self.dialect.do_execute(
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/engine/default.py", line 952, in do_execute
    cursor.execute(statement, parameters)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/dialects/sqlite/aiosqlite.py", line 183, in execute
    self._adapt_connection._handle_exception(error)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/dialects/sqlite/aiosqlite.py", line 343, in _handle_exception
    raise error
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/dialects/sqlite/aiosqlite.py", line 165, in execute
    self.await_(_cursor.execute(operation, parameters))
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/util/_concurrency_py3k.py", line 132, in await_only
    return current.parent.switch(awaitable)  # type: ignore[no-any-return,attr-defined] # noqa: E501
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/sqlalchemy/util/_concurrency_py3k.py", line 196, in greenlet_spawn
    value = await result
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/aiosqlite/cursor.py", line 40, in execute
    await self._execute(self._cursor.execute, sql, parameters)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/aiosqlite/cursor.py", line 32, in _execute
    return await self._conn._execute(fn, *args, **kwargs)
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/aiosqlite/core.py", line 160, in _execute
    return await future
  File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/aiosqlite/core.py", line 63, in _connection_worker_thread
    result = function()
sqlalchemy.exc.OperationalError: (sqlite3.OperationalError) user-defined function raised exception
[SQL: SELECT chat.id, chat.title, chat.updated_at, chat.created_at, chat.last_read_at, chat.archived
FROM chat
WHERE chat.user_id = ? AND JSON_EXTRACT(chat.meta, ?) IS NOT 1 AND chat.archived = 0 AND (lower(chat.title) LIKE lower(?) OR
        (
            EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.history.messages') AS history_message
                WHERE LOWER(CASE WHEN history_message.type = 'object'
                    THEN history_message.value->>'content' END) LIKE '%' || ? || '%'
            )
            OR EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.messages') AS legacy_message
                WHERE LOWER(CASE WHEN legacy_message.type = 'object'
                    THEN legacy_message.value->>'content' END) LIKE '%' || ? || '%'
            )
        )
         OR (lower(chat.title) LIKE lower(?) OR
        (
            EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.history.messages') AS history_message
                WHERE LOWER(CASE WHEN history_message.type = 'object'
                    THEN history_message.value->>'content' END) LIKE '%' || ? || '%'
            )
            OR EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.messages') AS legacy_message
                WHERE LOWER(CASE WHEN legacy_message.type = 'object'
                    THEN legacy_message.value->>'content' END) LIKE '%' || ? || '%'
            )
        )
        ) AND (lower(chat.title) LIKE lower(?) OR
        (
            EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.history.messages') AS history_message
                WHERE LOWER(CASE WHEN history_message.type = 'object'
                    THEN history_message.value->>'content' END) LIKE '%' || ? || '%'
            )
            OR EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.messages') AS legacy_message
                WHERE LOWER(CASE WHEN legacy_message.type = 'object'
                    THEN legacy_message.value->>'content' END) LIKE '%' || ? || '%'
            )
        )
        ) AND (lower(chat.title) LIKE lower(?) OR
        (
            EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.history.messages') AS history_message
                WHERE LOWER(CASE WHEN history_message.type = 'object'
                    THEN history_message.value->>'content' END) LIKE '%' || ? || '%'
            )
            OR EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.messages') AS legacy_message
                WHERE LOWER(CASE WHEN legacy_message.type = 'object'
                    THEN legacy_message.value->>'content' END) LIKE '%' || ? || '%'
            )
        )
        ) AND (lower(chat.title) LIKE lower(?) OR
        (
            EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.history.messages') AS history_message
                WHERE LOWER(CASE WHEN history_message.type = 'object'
                    THEN history_message.value->>'content' END) LIKE '%' || ? || '%'
            )
            OR EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.messages') AS legacy_message
                WHERE LOWER(CASE WHEN legacy_message.type = 'object'
                    THEN legacy_message.value->>'content' END) LIKE '%' || ? || '%'
            )
        )
        ) AND (lower(chat.title) LIKE lower(?) OR
        (
            EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.history.messages') AS history_message
                WHERE LOWER(CASE WHEN history_message.type = 'object'
                    THEN history_message.value->>'content' END) LIKE '%' || ? || '%'
            )
            OR EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.messages') AS legacy_message
                WHERE LOWER(CASE WHEN legacy_message.type = 'object'
                    THEN legacy_message.value->>'content' END) LIKE '%' || ? || '%'
            )
        )
        )) ORDER BY CASE WHEN (lower(chat.title) LIKE lower(?) OR
        (
            EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.history.messages') AS history_message
                WHERE LOWER(CASE WHEN history_message.type = 'object'
                    THEN history_message.value->>'content' END) LIKE '%' || ? || '%'
            )
            OR EXISTS (
                SELECT 1
                FROM json_each(Chat.chat, '$.messages') AS legacy_message
                WHERE LOWER(CASE WHEN legacy_message.type = 'object'
                    THEN legacy_message.value->>'content' END) LIKE '%' || ? || '%'
            )
        )
        ) THEN ? ELSE ? END, chat.updated_at DESC, chat.id
 LIMIT ? OFFSET ?]
[parameters: ('0b7dec3a-1679-46f4-b892-83f17a79e481', '$."internal"', '%context graph methods survey knowledge graph%', 'context graph methods survey knowledge graph', 'context graph methods survey knowledge graph', '%context%', 'context', 'context', '%graph%', 'graph', 'graph', '%methods%', 'methods', 'methods', '%survey%', 'survey', 'survey', '%knowledge%', 'knowledge', 'knowledge', '%context graph methods survey knowledge graph%', 'context graph methods survey knowledge graph', 'context graph methods survey knowledge graph', 0, 1, 15, 0)]
(Background on this error at: https://sqlalche.me/e/20/e3q8)
2026-11-02 19:05:29.505 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:60155 - "GET /api/v1/chats/pinned HTTP/1.1" 200
2026-11-02 19:05:29.533 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:60155 - "GET /api/v1/chats/pinned HTTP/1.1" 200
2026-11-02 19:05:29.576 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:61718 - "GET /api/v1/chats/?page=1 HTTP/1.1" 200
2026-11-02 19:05:29.620 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:60155 - "GET /api/v1/chats/?page=1 HTTP/1.1" 200
2026-11-02 19:05:29.653 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:61718 - "GET /api/v1/chats/?page=1 HTTP/1.1" 200
2026-11-02 19:05:29.670 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:60155 - "GET /api/v1/folders/ HTTP/1.1" 200
2026-11-02 19:05:29.672 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:54707 - "GET /api/v1/folders/shared HTTP/1.1" 200
2026-11-02 19:05:45.881 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:60998 - "GET /_app/version.json HTTP/1.1" 200
2026-11-02 19:05:46.051 | INFO     | uvicorn.protocols.http.httptools_impl:send:482 - 192.168.3.122:60998 - "GET /_app/version.json HTTP/1.1" 200
