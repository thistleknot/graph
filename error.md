Last login: Sun Oct 25 11:52:56 2026 from 192.168.3.122
PATH before profile: /usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin
sPATH after profile: /usr/share/Modules/bin:/var/lib/snapd/snap/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin
PATH before bash_profile: /usr/share/Modules/bin:/var/lib/snapd/snap/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin
PATH before bashrc: /usr/share/Modules/bin:/var/lib/snapd/snap/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin
PATH after bashrc: /usr/share/Modules/bin:/var/lib/snapd/snap/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin
creenPATH after bash_profile: /root/.nvm/versions/node/v19.9.0/bin:/root/.local/bin:/root/miniconda3/bin:/root/miniconda3/condabin:/usr/share/Modules/bin:/var/lib/snapd/snap/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/usr/local/cuda/bin:/root/bin
(base) [root@pve0 ~]# screen -R
There is a screen on:
        407343.pts-0.pve0       (Attached)
PATH before bashrc: /root/.nvm/versions/node/v19.9.0/bin:/root/.local/bin:/root/miniconda3/bin:/root/miniconda3/condabin:/usr/share/Modules/bin:/var/lib/snapd/snap/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/usr/local/cuda/bin:/root/bin:/root/.local/share/JetBrains/Toolbox/scripts
PATH after bashrc: /var/lib/snapd/snap/bin:/root/.nvm/versions/node/v19.9.0/bin:/root/.local/bin:/root/miniconda3/bin:/root/miniconda3/condabin:/usr/share/Modules/bin:/var/lib/snapd/snap/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/usr/local/cuda/bin:/root/bin:/root/.local/share/JetBrains/Toolbox/scripts
his(base) [root@pve0 ~]# history | grep mcp
  267  history | grep mcp
  271  ls mcpo
  272  history | grep mcpo
  274  cd /data/mcpo-venv/
  342  history | grep mcp
  370  cd /data/mcpo-venv/bin/
  374  history | grep mcpo
  375  cd /data/mcpo
  376   mcpo --port 8000 --api-key "" -- npx -y @modelcontextprotocol/server-memory
  377  ps aux | grep mcpo
  399  history | grep mcp
  400  history | grep mcpo
  401  cd /data/mcpo
  402  mcpo --port 8000 --api-key "" -- npx -y @modelcontextprotocol/server-memory
  404  pip install mcpo
  405  mcpo --port 8000 --api-key "" -- npx -y @modelcontextprotocol/server-memory
  406  ps aux | grep mcp
  918  history | grep mcpo
  950  history | grep mcp
  952  mcpo --port 8000 --api-key "" -- npx -y @modelcontextprotocol/server-memory
  976  history | grep mcp
  977  mcpo --port 8000 --api-key "" -- npx -y @modelcontextprotocol/server-memory
  992  history | grep mcp
(base) [root@pve0 ~]# cd /data/mcpo
(base) [root@pve0 mcpo]# history | grep conda
   24  conda activate open-webui
   40  conda active openwebui
   41  conda activate openwebui
   42  conda activate open-webui
   44  nano /root/miniconda3/envs/open-webui/lib/python3.11/.env
   65  nano /root/miniconda3/envs/open-webui/lib/python3.11/.env
   67  nano /root/miniconda3/envs/open-webui/lib/python3.11/.env
   69  nano /root/miniconda3/envs/open-webui/lib/python3.11/.env
   87  nano /root/miniconda3/envs/open-webui/lib/python3.11/site-packages/aiohappyeyeballs/impl.py
   88  cat /root/miniconda3/envs/open-webui/lib/python3.11/site-packages/aiohappyeyeballs/impl.py
   91  find /root/miniconda3/envs/open-webui/lib/python3.11/site-packages -name "webui.db" 2>/dev/null
   93  sqlite3 /root/miniconda3/envs/open-webui/lib/python3.11/site-packages/open_webui/data/webui.db << 'EOF'
  104  sqlite3 /root/miniconda3/envs/open-webui/lib/python3.11/site-packages/open_webui/data/webui.db << 'EOF'
  108  DB="/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/open_webui/data/webui.db"
  121  DB="/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/open_webui/data/webui.db"
  124  DB="/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/open_webui/data/webui.db"
  163  conda deactivate
  249  conda deactivate
  259  history | grep conda
  260  conda actiate openwebui
  261  conda actiate open-webui
  277  conda deactivate
  281  ls /root/miniconda3/envs/open-webui/
  282  conda activate open-webui
  285  conda activate open-webui
  288  conda deactivate
  290  conda deactivate
  292  conda activate open-webui
  298  ls /root/miniconda3/envs/open-webui/lib/python3.11/site-packages/open_webui/data/webui.db
  300  conda activate open-webui
  302  conda deactivate
  307  conda deactivate
  345  conda activate open-webui
  357  conda deactivate
  362  conda deactivate
  369  conda deactivate
  385  conda deactivate
  411  cd /root/miniconda3/envs/open-webui/
  417  nano /root/miniconda3/envs/open-webui/lib/python3.11/.env
  611  conda activate open-webui
  915  conda activate open-webui
  951  conda activate open-webui
  975  conda activate open-webui
  994  history | grep conda
(base) [root@pve0 mcpo]# conda activate !915
conda activate conda activate open-webui

ArgumentError: activate does not accept more than one argument:
['conda', 'open-webui']


(base) [root@pve0 mcpo]# !915
conda activate open-webui
(open-webui) [root@pve0 mcpo]# !977
mcpo --port 8000 --api-key "" -- npx -y @modelcontextprotocol/server-memory
/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/click/core.py:1223: UserWarning: The parameter -k is used more than once. Remove its duplicate as parameters should be unique.
  parser = self.make_parser(ctx)
/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/click/core.py:1216: UserWarning: The parameter -k is used more than once. Remove its duplicate as parameters should be unique.
  self.parse_args(ctx, args)
Starting MCP OpenAPI Proxy on 0.0.0.0:8000 with command: npx -y @modelcontextprotocol/server-memory
INFO:     Started server process [1541901]
INFO:     Waiting for application startup.
Knowledge Graph MCP Server running on stdio
npm notice
npm notice New major version of npm available! 9.6.3 -> 12.2.1
npm notice Changelog: https://github.com/npm/cli/releases/tag/v12.2.1
npm notice Run npm install -g npm@12.2.1 to update!
npm notice
ERROR:      + Exception Group Traceback (most recent call last):
  |   File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/starlette/routing.py", line 694, in lifespan
  |     async with self.lifespan_context(app) as maybe_state:
  |   File "/root/miniconda3/envs/open-webui/lib/python3.11/contextlib.py", line 210, in __aenter__
  |     return await anext(self.gen)
  |            ^^^^^^^^^^^^^^^^^^^^^
  |   File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/mcpo/main.py", line 134, in lifespan
  |     async with stdio_client(server_params) as (reader, writer):
  |   File "/root/miniconda3/envs/open-webui/lib/python3.11/contextlib.py", line 231, in __aexit__
  |     await self.gen.athrow(typ, value, traceback)
  |   File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/mcp/client/stdio.py", line 201, in stdio_client
  |     async with anyio.create_task_group() as tg:
  |   File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/anyio/_backends/_asyncio.py", line 783, in __aexit__
  |     raise BaseExceptionGroup(
  | ExceptionGroup: unhandled errors in a TaskGroup (1 sub-exception)
  +-+---------------- 1 ----------------
    | Exception Group Traceback (most recent call last):
    |   File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/mcp/client/stdio.py", line 205, in stdio_client
    |     yield read_stream, write_stream
    |   File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/mcpo/main.py", line 135, in lifespan
    |     async with ClientSession(reader, writer) as session:
    |   File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/mcp/client/session.py", line 514, in __aexit__
    |     result = await self._task_group.__aexit__(exc_type, exc_val, exc_tb)
    |              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    |   File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/anyio/_backends/_asyncio.py", line 783, in __aexit__
    |     raise BaseExceptionGroup(
    | ExceptionGroup: unhandled errors in a TaskGroup (1 sub-exception)
    +-+---------------- 1 ----------------
      | Traceback (most recent call last):
      |   File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/mcpo/main.py", line 137, in lifespan
      |     await create_dynamic_endpoints(app, api_dependency=api_dependency)
      |   File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/mcpo/main.py", line 56, in create_dynamic_endpoints
      |     schema = tool.inputSchema
      |              ^^^^^^^^^^^^^^^^
      |   File "/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/pydantic/main.py", line 1042, in __getattr__
      |     raise AttributeError(f'{type(self).__name__!r} object has no attribute {item!r}')
      | AttributeError: 'Tool' object has no attribute 'inputSchema'
      +------------------------------------

ERROR:    Application startup failed. Exiting.
(open-webui) [root@pve0 mcpo]# npm install -g npm@12.2.1
npm ERR! code EBADENGINE
npm ERR! engine Unsupported engine
npm ERR! engine Not compatible with your version of node/npm: npm@12.2.1
npm ERR! notsup Not compatible with your version of node/npm: npm@12.2.1
npm ERR! notsup Required: {"node":"^22.22.2 || ^24.15.0 || >=26.0.0"}
npm ERR! notsup Actual:   {"npm":"9.6.3","node":"v19.9.0"}

npm ERR! A complete log of this run can be found in: /root/.npm/_logs/2026-10-30T00_05_28_403Z-debug-0.log
(open-webui) [root@pve0 mcpo]# git pull
remote: Enumerating objects: 40, done.
remote: Counting objects: 100% (18/18), done.
remote: Total 40 (delta 18), reused 18 (delta 18), pack-reused 22 (from 1)
Unpacking objects: 100% (40/40), 11.28 KiB | 1.13 MiB/s, done.
From https://github.com/open-webui/mcpo
   91e8f94..788ff92  main           -> origin/main
   1fe1228..f67eaf0  dev            -> origin/dev
 * [new branch]      issues/239     -> origin/issues/239
 * [new branch]      issues_cleanup -> origin/issues_cleanup
 * [new tag]         v0.0.20        -> v0.0.20
Updating 91e8f94..788ff92
Fast-forward
 .gitignore             |   2 +
 CHANGELOG.md           |  18 +++++
 pyproject.toml         |   2 +-
 src/mcpo/main.py       | 265 +++++++++++++++++++++++++++++++++++++++++++++++-------------
 src/mcpo/utils/main.py | 308 ++++++++++++++++++++++++++++++++++++----------------------------------
 5 files changed, 391 insertions(+), 204 deletions(-)
(open-webui) [root@pve0 mcpo]# pip install -r requi
(open-webui) [root@pve0 mcpo]# git pull
(open-webui) [root@pve0 mcpo]# ls -latr
total 340
drwxrwxrwx   3 root root   4096 Apr  5  2025 src
-rwxrwxrwx   1 root root 104302 Apr  5  2025 mcpo.md
drwxrwxrwx   6 root root   4096 Apr  5  2025 servers
-rw-r--r--   1 root root   5783 Apr 12  2025 query.py
-rw-r--r--   1 root root   5653 Apr 12  2025 clear.py
-rwxr-xr-x   1 root root   1770 Apr 12  2025 test_mcpo.sh
-rw-r--r--   1 root root    132 Jul 16  2025 mcp-config.json
drwxrwxrwx   4 root root   4096 Sep 15  2025 .github
-rw-r--r--   1 root root   1090 Sep 15  2025 LICENSE
-rw-r--r--   1 root root   1129 Sep 15  2025 .dockerignore
-rw-r--r--   1 root root   1114 Sep 15  2025 Dockerfile
-rw-r--r--   1 root root   8703 Dec 26  2025 README.md
-rw-r--r--   1 root root   7261 Dec 26  2025 OAUTH_GUIDE.md
-rw-r--r--   1 root root 127110 Dec 26  2025 uv.lock
-rw-r--r--   1 root root     16 Feb 21  2026 .webui_secret_key
drwxr-xr-x 104 root root   4096 Sep 26 04:54 ..
-rw-r--r--   1 root root    156 Oct 29 17:05 .gitignore
-rw-r--r--   1 root root  13200 Oct 29 17:05 CHANGELOG.md
-rw-r--r--   1 root root    713 Oct 29 17:05 pyproject.toml
drwxrwxrwx   6 root root   4096 Oct 29 17:05 .
drwxrwxrwx   8 root root   4096 Oct 29 17:05 .git
(open-webui) [root@pve0 mcpo]# npm install -g npm@12.2.1
npm ERR! code EBADENGINE
npm ERR! engine Unsupported engine
npm ERR! engine Not compatible with your version of node/npm: npm@12.2.1
npm ERR! notsup Not compatible with your version of node/npm: npm@12.2.1
npm ERR! notsup Required: {"node":"^22.22.2 || ^24.15.0 || >=26.0.0"}
npm ERR! notsup Actual:   {"npm":"9.6.3","node":"v19.9.0"}

npm ERR! A complete log of this run can be found in: /root/.npm/_logs/2026-10-30T00_05_48_461Z-debug-0.log
(open-webui) [root@pve0 mcpo]# claude
bash: claude: command not found...

(open-webui) [root@pve0 mcpo]# codex
bash: codex: command not found...
Similar command is: 'code'
(open-webui) [root@pve0 mcpo]# code
You are trying to start Visual Studio Code as a super user which isn't recommended. If this was intended, please add the argument `--no-sandbox` and specify an alternate user data directory using the `--user-data-dir` argument.
(open-webui) [root@pve0 mcpo]# classifier_tester
(open-webui) [root@pve0 mcpo]#
