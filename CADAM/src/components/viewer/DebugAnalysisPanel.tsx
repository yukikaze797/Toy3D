import { useState } from 'react';
import { cn } from '@/lib/utils';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { AnalysisResult } from '@/services/modifyChatService';
import { VerificationResult } from '@/hooks/useModifyOpenSCAD';

interface DebugAnalysisPanelProps {
  data: AnalysisResult | null;
  isRunning: boolean;
  onAnalyze: () => void;
  // OpenSCAD 编译验证
  openscadVerifications?: Map<string, VerificationResult>;
  isOpenSCADCompiling?: boolean;
}

export function DebugAnalysisPanel({
  data,
  isRunning,
  onAnalyze,
  openscadVerifications,
  isOpenSCADCompiling,
}: DebugAnalysisPanelProps) {
  const [activeTab, setActiveTab] = useState('images');

  return (
    <div className="h-full w-full bg-[#1e1e1e] border-l border-[#2a2a2a] flex flex-col">
      {/* Header */}
      <div className="flex h-14 items-center justify-between border-b border-[#2a2a2a] px-4">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold tracking-wider text-blue-400 uppercase">
            ⚙ Reco Debug
          </span>
          {data?.project_name && (
            <span className="text-xs text-gray-500">({data.project_name})</span>
          )}
        </div>
      </div>

      {/* Tabs */}
      <Tabs value={activeTab} onValueChange={setActiveTab} className="flex-1 flex flex-col min-h-0">
        <div className="border-b border-[#2a2a2a] px-2 shrink-0">
          <TabsList className="bg-transparent h-10 gap-0">
            <TabsTrigger
              value="images"
              className="text-xs data-[state=active]:bg-[#2a2a2a] data-[state=active]:text-blue-400 rounded-none"
            >
              📸 切片图
            </TabsTrigger>
            <TabsTrigger
              value="holes"
              className="text-xs data-[state=active]:bg-[#2a2a2a] data-[state=active]:text-blue-400 rounded-none"
            >
              🕳 孔洞 ({data?.hole_count ?? 0})
            </TabsTrigger>
            <TabsTrigger
              value="mesh"
              className="text-xs data-[state=active]:bg-[#2a2a2a] data-[state=active]:text-blue-400 rounded-none"
            >
              📐 网格
            </TabsTrigger>
            <TabsTrigger
              value="openscad"
              className="text-xs data-[state=active]:bg-[#2a2a2a] data-[state=active]:text-green-400 rounded-none relative"
            >
              🔧 验证
              {isOpenSCADCompiling && (
                <span className="absolute -top-0.5 -right-0.5 w-2 h-2 bg-green-400 rounded-full animate-pulse" />
              )}
              {!isOpenSCADCompiling && openscadVerifications && openscadVerifications.size > 0 && (
                <span className="ml-1 text-[10px] text-gray-500">
                  ({openscadVerifications.size})
                </span>
              )}
            </TabsTrigger>
          </TabsList>
        </div>

        {/* Scrollable content area - min height 0 to allow flex shrink */}
        <div className="flex-1 overflow-y-auto min-h-0">
          {isRunning && (
            <div className="flex flex-col items-center justify-center h-full gap-3 p-6">
              <div className="animate-spin h-8 w-8 border-2 border-blue-400 border-t-transparent rounded-full" />
              <p className="text-sm text-gray-400">正在分析中...</p>
            </div>
          )}

          {/* Empty state: only show when no data AND no verifications AND not running */}
          {!data && !isRunning && (!openscadVerifications || openscadVerifications.size === 0) && (
            <div className="flex flex-col items-center justify-center h-full gap-4 p-6">
              <p className="text-sm text-gray-500 text-center">
                尚未加载分析数据<br />
                上传并发送 STL 后可触发分析
              </p>
            </div>
          )}

          {!isRunning && (data || (openscadVerifications && openscadVerifications.size > 0)) && (
            <>
              {/* Images tab: only depth images (filter out mono) */}
              {activeTab === 'images' && data && (
                <div className="p-4 space-y-4">
                  {data.images?.filter(img => img.type === 'depth').map((img, i) => (
                    <div key={i} className="space-y-1">
                      <div className="flex items-center justify-between">
                        <span className="text-xs text-gray-400 font-mono">
                          {img.axis} / {img.type === 'depth' ? '深度图' : ''}
                        </span>
                      </div>
                      <div className="bg-[#0a0a0a] rounded-lg overflow-hidden border border-[#333]">
                        <img
                          src={`data:image/png;base64,${img.png_base64}`}
                          alt={`${img.axis} ${img.type}`}
                          className="w-full h-auto"
                        />
                      </div>
                    </div>
                  ))}
                  {(!data.images || data.images.filter(img => img.type === 'depth').length === 0) && (
                    <p className="text-xs text-gray-500 text-center py-8">暂无切片图片数据</p>
                  )}
                </div>
              )}

              {/* Holes tab */}
              {activeTab === 'holes' && data && (
                <div className="p-4 space-y-3">
                  {data.summary && (
                    <div className="grid grid-cols-2 gap-2 mb-4">
                      <div className="bg-[#0a0a0a] rounded-lg p-3 border border-[#333]">
                        <p className="text-xs text-gray-500">总孔数</p>
                        <p className="text-lg font-bold text-white">{data.summary.total_holes}</p>
                      </div>
                      <div className="bg-[#0a0a0a] rounded-lg p-3 border border-[#333]">
                        <p className="text-xs text-gray-500">Z轴孔</p>
                        <p className="text-lg font-bold text-blue-400">{data.summary.z_axis_holes}</p>
                      </div>
                      <div className="bg-[#0a0a0a] rounded-lg p-3 border border-[#333]">
                        <p className="text-xs text-gray-500">X轴孔</p>
                        <p className="text-lg font-bold text-green-400">{data.summary.x_axis_holes}</p>
                      </div>
                      <div className="bg-[#0a0a0a] rounded-lg p-3 border border-[#333]">
                        <p className="text-xs text-gray-500">Y轴孔</p>
                        <p className="text-lg font-bold text-yellow-400">{data.summary.y_axis_holes}</p>
                      </div>
                    </div>
                  )}

                  {data.holes.map((hole) => (
                    <div
                      key={hole.id}
                      className="bg-[#0a0a0a] rounded-lg p-3 border border-[#333] space-y-1"
                    >
                      <div className="flex items-center justify-between">
                        <span className="text-sm font-mono text-blue-300">
                          #{hole.id} · {hole.axis}-axis
                        </span>
                        <span className="text-xs text-gray-500">
                          深度: {hole.depth_mm.toFixed(1)}mm
                        </span>
                      </div>
                      <div className="text-xs text-gray-400 font-mono">
                        中心: ({hole.center_mm[0].toFixed(1)}, {hole.center_mm[1].toFixed(1)}, {hole.center_mm[2].toFixed(1)})
                      </div>
                      <div className="text-xs text-gray-400 font-mono">
                        尺寸: {hole.dimensions_mm[0].toFixed(1)} × {hole.dimensions_mm[1].toFixed(1)} × {hole.dimensions_mm[2].toFixed(1)} mm
                      </div>
                    </div>
                  ))}

                  {data.holes.length === 0 && (
                    <p className="text-xs text-gray-500 text-center py-8">未检测到孔洞</p>
                  )}
                </div>
              )}

              {/* Mesh info tab */}
              {activeTab === 'mesh' && data && data.mesh_info && (
                <div className="p-4 space-y-3">
                  <div className="grid grid-cols-2 gap-2">
                    <div className="bg-[#0a0a0a] rounded-lg p-3 border border-[#333]">
                      <p className="text-xs text-gray-500">三角面</p>
                      <p className="text-sm font-bold text-white">{data.mesh_info.triangle_count.toLocaleString()}</p>
                    </div>
                    <div className="bg-[#0a0a0a] rounded-lg p-3 border border-[#333]">
                      <p className="text-xs text-gray-500">顶点</p>
                      <p className="text-sm font-bold text-white">{data.mesh_info.vertex_count.toLocaleString()}</p>
                    </div>
                  </div>

                  <div className="bg-[#0a0a0a] rounded-lg p-3 border border-[#333] space-y-1">
                    <p className="text-xs text-gray-500">包围盒尺寸 (mm)</p>
                    <div className="grid grid-cols-3 gap-2">
                      <div>
                        <p className="text-xs text-gray-500">X</p>
                        <p className="text-sm font-mono text-white">{data.mesh_info.dimensions_mm[0].toFixed(1)}</p>
                      </div>
                      <div>
                        <p className="text-xs text-gray-500">Y</p>
                        <p className="text-sm font-mono text-white">{data.mesh_info.dimensions_mm[1].toFixed(1)}</p>
                      </div>
                      <div>
                        <p className="text-xs text-gray-500">Z</p>
                        <p className="text-sm font-mono text-white">{data.mesh_info.dimensions_mm[2].toFixed(1)}</p>
                      </div>
                    </div>
                  </div>

                  <div className="bg-[#0a0a0a] rounded-lg p-3 border border-[#333] space-y-1">
                    <p className="text-xs text-gray-500">包围盒范围 (mm)</p>
                    <div className="text-xs font-mono text-gray-400">
                      <p>Min: ({data.mesh_info.bounding_box.min.map(v => v.toFixed(1)).join(', ')})</p>
                      <p>Max: ({data.mesh_info.bounding_box.max.map(v => v.toFixed(1)).join(', ')})</p>
                    </div>
                  </div>

                  <div className="bg-[#0a0a0a] rounded-lg p-3 border border-[#333]">
                    <p className="text-xs text-gray-500">服务端耗时</p>
                    <p className="text-sm font-mono text-gray-300">
                      {data.execution_time_ms ? (data.execution_time_ms / 1000).toFixed(1) : '?'}s
                    </p>
                  </div>
                </div>
              )}

              {/* OpenSCAD Verification tab */}
              {activeTab === 'openscad' && (
                <div className="p-4 space-y-4">
                  {/* Compiling state */}
                  {isOpenSCADCompiling && (
                    <div className="flex flex-col items-center justify-center py-8 gap-3">
                      <div className="animate-spin h-8 w-8 border-2 border-green-400 border-t-transparent rounded-full" />
                      <p className="text-sm text-gray-400">正在编译 OpenSCAD 并渲染六视图...</p>
                    </div>
                  )}

                  {/* No verifications yet */}
                  {!isOpenSCADCompiling && (!openscadVerifications || openscadVerifications.size === 0) && (
                    <div className="flex flex-col items-center justify-center py-8 gap-2">
                      <p className="text-sm text-gray-500 text-center">
                        AI 助手回复后自动编译验证<br />
                        <span className="text-xs text-gray-600">需包含 artifact.code 或 ```openscad 代码块</span>
                      </p>
                    </div>
                  )}

                  {/* Verification results */}
                  {openscadVerifications && openscadVerifications.size > 0 && (
                    <div className="space-y-4">
                      {Array.from(openscadVerifications.values()).map((v) => (
                        <div
                          key={v.messageId}
                          className="bg-[#0a0a0a] rounded-lg border border-[#333] overflow-hidden"
                        >
                          {/* Status header */}
                          <div className={cn(
                            "px-3 py-2 border-b border-[#333] flex items-center gap-2",
                            v.status === 'compiling' && "bg-green-900/20",
                            v.status === 'success' && "bg-green-900/20",
                            v.status === 'error' && "bg-red-900/20",
                          )}>
                            {v.status === 'compiling' && (
                              <div className="animate-spin h-3 w-3 border border-green-400 border-t-transparent rounded-full" />
                            )}
                            {v.status === 'success' && <span className="text-green-400 text-xs">✅</span>}
                            {v.status === 'error' && <span className="text-red-400 text-xs">❌</span>}
                            <span className={cn(
                              "text-xs font-medium",
                              v.status === 'success' && "text-green-400",
                              v.status === 'error' && "text-red-400",
                              v.status === 'compiling' && "text-green-400",
                            )}>
                              {v.status === 'success' && '编译成功'}
                              {v.status === 'error' && '编译失败'}
                              {v.status === 'compiling' && '编译中...'}
                            </span>
                            <span className="text-[10px] text-gray-600 ml-auto">
                              {v.renderImages.length} 视图
                            </span>
                          </div>

                          {/* Error message */}
                          {v.status === 'error' && v.error && (
                            <div className="px-3 py-2 bg-red-900/10">
                              <pre className="text-[10px] text-red-300 font-mono whitespace-pre-wrap break-all max-h-24 overflow-y-auto">
                                {v.error}
                              </pre>
                            </div>
                          )}

                          {/* Success: show render images */}
                          {v.status === 'success' && v.renderImages.length > 0 && (
                            <div className="p-2">
                              <div className="grid grid-cols-3 gap-1">
                                {v.renderImages.map((img, idx) => (
                                  <div key={idx} className="bg-[#1a1a1a] rounded overflow-hidden border border-[#2a2a2a]">
                                    <img
                                      src={`data:image/png;base64,${img.base64}`}
                                      alt={img.direction || `View ${idx}`}
                                      className="w-full h-auto"
                                      title={img.direction || `Render ${idx}`}
                                    />
                                    {img.direction && (
                                      <div className="px-1 py-0.5">
                                        <p className="text-[9px] text-gray-500 truncate">{img.direction}</p>
                                      </div>
                                    )}
                                  </div>
                                ))}
                              </div>
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      </Tabs>

      {/* Footer trigger button - always visible */}
      <div className="border-t border-[#2a2a2a] p-3 shrink-0">
        {data ? (
          <div className="flex items-center justify-between">
            <span className="text-xs text-green-400">✅ 分析完成</span>
            <button
              onClick={onAnalyze}
              disabled={isRunning}
              className="text-xs bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white px-3 py-1.5 rounded transition-colors"
            >
              {isRunning ? '分析中...' : '重新分析'}
            </button>
          </div>
        ) : (
          <button
            onClick={onAnalyze}
            disabled={isRunning}
            className="w-full text-xs bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white py-2 rounded transition-colors"
          >
            {isRunning ? '分析中...' : '运行 Reco 分析'}
          </button>
        )}
      </div>
    </div>
  );
}
