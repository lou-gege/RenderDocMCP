"""
Pipeline state service for RenderDoc.
"""

import renderdoc as rd

from ..utils import Parsers, Serializers, Helpers


class PipelineService:
    """Pipeline state service"""

    def __init__(self, ctx, invoke_fn):
        self.ctx = ctx
        self._invoke = invoke_fn

    def get_shader_info(self, event_id, stage):
        """Get shader information for a specific stage"""
        if not self.ctx.IsCaptureLoaded():
            raise ValueError("No capture loaded")

        result = {"shader": None, "error": None}

        def callback(controller):
            controller.SetFrameEvent(event_id, True)

            pipe = controller.GetPipelineState()
            stage_enum = Parsers.parse_stage(stage)

            shader = pipe.GetShader(stage_enum)
            if shader == rd.ResourceId.Null():
                result["error"] = "No %s shader bound" % stage
                return

            entry = pipe.GetShaderEntryPoint(stage_enum)
            reflection = pipe.GetShaderReflection(stage_enum)

            shader_info = {
                "resource_id": str(shader),
                "entry_point": entry,
                "stage": stage,
            }

            # Get disassembly
            try:
                targets = controller.GetDisassemblyTargets(True)
                if targets:
                    disasm = controller.DisassembleShader(
                        pipe.GetGraphicsPipelineObject(), reflection, targets[0]
                    )
                    shader_info["disassembly"] = disasm
            except Exception as e:
                shader_info["disassembly_error"] = str(e)

            # Get constant buffer info
            if reflection:
                shader_info["constant_buffers"] = self._get_cbuffer_info(
                    controller, pipe, reflection, stage_enum
                )
                shader_info["resources"] = self._get_resource_bindings(reflection)

            result["shader"] = shader_info

        self._invoke(callback)

        if result["error"]:
            raise ValueError(result["error"])
        return result["shader"]

    def get_pipeline_state(self, event_id):
        """Get full pipeline state at an event"""
        if not self.ctx.IsCaptureLoaded():
            raise ValueError("No capture loaded")

        result = {"pipeline": None, "error": None}

        def callback(controller):
            controller.SetFrameEvent(event_id, True)

            pipe = controller.GetPipelineState()
            api = controller.GetAPIProperties().pipelineType

            pipeline_info = {
                "event_id": event_id,
                "api": str(api),
            }

            # Shader stages with detailed bindings
            stages = {}
            stage_list = Helpers.get_all_shader_stages()
            for stage in stage_list:
                shader = pipe.GetShader(stage)
                if shader != rd.ResourceId.Null():
                    stage_info = {
                        "resource_id": str(shader),
                        "entry_point": pipe.GetShaderEntryPoint(stage),
                    }

                    reflection = pipe.GetShaderReflection(stage)

                    stage_info["resources"] = self._get_stage_resources(
                        controller, pipe, stage, reflection
                    )
                    stage_info["uavs"] = self._get_stage_uavs(
                        controller, pipe, stage, reflection
                    )
                    stage_info["samplers"] = self._get_stage_samplers(
                        pipe, stage, reflection
                    )
                    stage_info["constant_buffers"] = self._get_stage_cbuffers(
                        controller, pipe, stage, reflection
                    )

                    stages[str(stage)] = stage_info

            pipeline_info["shaders"] = stages

            # Viewport and scissor (using Common Pipeline State Abstraction)
            try:
                viewports = []
                for i in range(16):
                    try:
                        vp = pipe.GetViewport(i)
                        if vp.width > 0:
                            viewports.append(
                                {
                                    "x": vp.x,
                                    "y": vp.y,
                                    "width": vp.width,
                                    "height": vp.height,
                                    "min_depth": vp.minDepth,
                                    "max_depth": vp.maxDepth,
                                }
                            )
                    except (IndexError, RuntimeError):
                        break
                pipeline_info["viewports"] = viewports
            except Exception as e:
                pipeline_info["viewports_error"] = str(e)

            # Render targets (using Common Pipeline State Abstraction)
            try:
                rts = []
                output_targets = pipe.GetOutputTargets()
                for i, rt in enumerate(output_targets):
                    if rt.resource != rd.ResourceId.Null():
                        rts.append({"index": i, "resource_id": str(rt.resource)})
                pipeline_info["render_targets"] = rts

                depth = pipe.GetDepthTarget()
                if depth.resource != rd.ResourceId.Null():
                    pipeline_info["depth_target"] = str(depth.resource)
            except Exception as e:
                pipeline_info["render_targets_error"] = str(e)

            # Input assembly (using Common Pipeline State Abstraction)
            try:
                topo = pipe.GetPrimitiveTopology()
                pipeline_info["input_assembly"] = {"topology": str(topo)}
            except Exception as e:
                pipeline_info["input_assembly_error"] = str(e)

            # Blend state (using Common Pipeline State Abstraction)
            try:
                pipeline_info["blend_state"] = self._get_blend_state(pipe)
            except Exception as e:
                pipeline_info["blend_state_error"] = str(e)

            # Depth/Stencil state (Depth: API-specific native state, Stencil: common API)
            try:
                pipeline_info["depth_stencil_state"] = self._get_depth_stencil_state(
                    pipe, controller, api
                )
            except Exception as e:
                pipeline_info["depth_stencil_state_error"] = str(e)

            # Rasterizer state (API-specific native state)
            try:
                pipeline_info["rasterizer_state"] = self._get_rasterizer_state(
                    controller, api
                )
            except Exception as e:
                pipeline_info["rasterizer_state_error"] = str(e)

            result["pipeline"] = pipeline_info

        self._invoke(callback)

        if result["error"]:
            raise ValueError(result["error"])
        return result["pipeline"]

    def _get_stage_resources(self, controller, pipe, stage, reflection):
        """Get shader resource views (SRVs) for a stage"""
        resources = []
        try:
            srvs = pipe.GetReadOnlyResources(stage, False)

            name_map = {}
            if reflection:
                for res in reflection.readOnlyResources:
                    name_map[res.fixedBindNumber] = res.name

            for srv in srvs:
                if srv.descriptor.resource == rd.ResourceId.Null():
                    continue

                slot = srv.access.index
                res_info = {
                    "slot": slot,
                    "name": name_map.get(slot, ""),
                    "resource_id": str(srv.descriptor.resource),
                }

                res_info.update(
                    self._get_resource_details(controller, srv.descriptor.resource)
                )

                res_info["first_mip"] = srv.descriptor.firstMip
                res_info["num_mips"] = srv.descriptor.numMips
                res_info["first_slice"] = srv.descriptor.firstSlice
                res_info["num_slices"] = srv.descriptor.numSlices

                resources.append(res_info)
        except Exception as e:
            resources.append({"error": str(e)})

        return resources

    def _get_blend_state(self, pipe):
        """Get color blend state using Common Pipeline State Abstraction"""
        blends = []
        color_blends = pipe.GetColorBlends()
        for cb in color_blends:
            blend_entry = {
                "enabled": cb.enabled,
                "color_blend": {
                    "source": str(cb.colorBlend.source),
                    "destination": str(cb.colorBlend.destination),
                    "operation": str(cb.colorBlend.operation),
                },
                "alpha_blend": {
                    "source": str(cb.alphaBlend.source),
                    "destination": str(cb.alphaBlend.destination),
                    "operation": str(cb.alphaBlend.operation),
                },
                "write_mask": cb.writeMask,
                "logic_operation_enabled": cb.logicOperationEnabled,
                "logic_operation": str(cb.logicOperation),
            }
            blends.append(blend_entry)

        return {
            "independent_blend": pipe.IsIndependentBlendingEnabled(),
            "blends": blends,
        }

    def _get_depth_stencil_state(self, pipe, controller, api):
        """Get depth/stencil state (Depth: API-specific, Stencil: common API)"""
        ds_state = {}

        # Depth state - requires API-specific native state access
        if api == rd.GraphicsAPI.D3D11:
            ds = controller.GetD3D11PipelineState().outputMerger.depthStencilState
            ds_state["depth_enable"] = ds.depthEnable
            ds_state["depth_function"] = str(ds.depthFunction)
            ds_state["depth_writes"] = ds.depthWrites
        elif api == rd.GraphicsAPI.D3D12:
            ds = controller.GetD3D12PipelineState().outputMerger.depthStencilState
            ds_state["depth_enable"] = ds.depthEnable
            ds_state["depth_function"] = str(ds.depthFunction)
            ds_state["depth_writes"] = ds.depthWrites
        elif api == rd.GraphicsAPI.OpenGL:
            ds = controller.GetGLPipelineState().depthState
            ds_state["depth_enable"] = ds.depthEnable
            ds_state["depth_function"] = str(ds.depthFunction)
            ds_state["depth_writes"] = ds.depthWrites
        elif api == rd.GraphicsAPI.Vulkan:
            ds = controller.GetVulkanPipelineState().depthStencil
            ds_state["depth_enable"] = ds.depthTestEnable
            ds_state["depth_function"] = str(ds.depthFunction)
            ds_state["depth_writes"] = ds.depthWriteEnable
        else:
            raise ValueError("Unsupported API for depth state: %s" % str(api))

        # Stencil state - using Common Pipeline State Abstraction
        try:
            front, back = pipe.GetStencilFaces()
            ds_state["stencil_front"] = {
                "function": str(front.function),
                "pass_op": str(front.passOperation),
                "fail_op": str(front.failOperation),
                "depth_fail_op": str(front.depthFailOperation),
                "compare_mask": front.compareMask,
                "write_mask": front.writeMask,
                "reference": front.reference,
            }
            ds_state["stencil_back"] = {
                "function": str(back.function),
                "pass_op": str(back.passOperation),
                "fail_op": str(back.failOperation),
                "depth_fail_op": str(back.depthFailOperation),
                "compare_mask": back.compareMask,
                "write_mask": back.writeMask,
                "reference": back.reference,
            }
        except Exception as e:
            ds_state["stencil_error"] = str(e)

        return ds_state

    def _get_rasterizer_state(self, controller, api):
        """Get rasterizer state from API-specific native state"""
        if api == rd.GraphicsAPI.D3D11:
            rs = controller.GetD3D11PipelineState().rasterizer.state
            return {
                "cull_mode": str(rs.cullMode),
                "fill_mode": str(rs.fillMode),
                "front_ccw": rs.frontCCW,
                "depth_bias": rs.depthBias,
                "slope_scaled_depth_bias": rs.slopeScaledDepthBias,
                "depth_bias_clamp": rs.depthBiasClamp,
            }
        elif api == rd.GraphicsAPI.D3D12:
            rs = controller.GetD3D12PipelineState().rasterizer.state
            return {
                "cull_mode": str(rs.cullMode),
                "fill_mode": str(rs.fillMode),
                "front_ccw": rs.frontCCW,
                "depth_bias": rs.depthBias,
                "slope_scaled_depth_bias": rs.slopeScaledDepthBias,
                "depth_bias_clamp": rs.depthBiasClamp,
            }
        elif api == rd.GraphicsAPI.OpenGL:
            rs = controller.GetGLPipelineState().rasterizer.state
            return {
                "cull_mode": str(rs.cullMode),
                "fill_mode": str(rs.fillMode),
                "front_ccw": rs.frontCCW,
                "depth_bias": rs.depthBias,
                "slope_scaled_depth_bias": rs.slopeScaledDepthBias,
                "depth_bias_clamp": rs.offsetClamp,
            }
        elif api == rd.GraphicsAPI.Vulkan:
            rs = controller.GetVulkanPipelineState().rasterizer
            return {
                "cull_mode": str(rs.cullMode),
                "fill_mode": str(rs.fillMode),
                "front_ccw": rs.frontCCW,
                "depth_bias": rs.depthBias,
                "slope_scaled_depth_bias": rs.slopeScaledDepthBias,
                "depth_bias_clamp": rs.depthBiasClamp,
            }
        else:
            raise ValueError("Unsupported API for rasterizer state: %s" % str(api))

    def _get_stage_uavs(self, controller, pipe, stage, reflection):
        """Get unordered access views (UAVs) for a stage"""
        uavs = []
        try:
            uav_list = pipe.GetReadWriteResources(stage, False)

            name_map = {}
            if reflection:
                for res in reflection.readWriteResources:
                    name_map[res.fixedBindNumber] = res.name

            for uav in uav_list:
                if uav.descriptor.resource == rd.ResourceId.Null():
                    continue

                slot = uav.access.index
                uav_info = {
                    "slot": slot,
                    "name": name_map.get(slot, ""),
                    "resource_id": str(uav.descriptor.resource),
                }

                uav_info.update(
                    self._get_resource_details(controller, uav.descriptor.resource)
                )

                uav_info["first_element"] = uav.descriptor.firstMip
                uav_info["num_elements"] = uav.descriptor.numMips

                uavs.append(uav_info)
        except Exception as e:
            uavs.append({"error": str(e)})

        return uavs

    def _get_stage_samplers(self, pipe, stage, reflection):
        """Get samplers for a stage"""
        samplers = []
        try:
            sampler_list = pipe.GetSamplers(stage, False)

            name_map = {}
            if reflection:
                for samp in reflection.samplers:
                    name_map[samp.fixedBindNumber] = samp.name

            for samp in sampler_list:
                slot = samp.access.index
                samp_info = {
                    "slot": slot,
                    "name": name_map.get(slot, ""),
                }

                desc = samp.descriptor
                try:
                    samp_info["address_u"] = str(desc.addressU)
                    samp_info["address_v"] = str(desc.addressV)
                    samp_info["address_w"] = str(desc.addressW)
                except AttributeError:
                    pass

                try:
                    samp_info["filter"] = str(desc.filter)
                except AttributeError:
                    pass

                try:
                    samp_info["max_anisotropy"] = desc.maxAnisotropy
                except AttributeError:
                    pass

                try:
                    samp_info["min_lod"] = desc.minLOD
                    samp_info["max_lod"] = desc.maxLOD
                    samp_info["mip_lod_bias"] = desc.mipLODBias
                except AttributeError:
                    pass

                try:
                    samp_info["border_color"] = [
                        desc.borderColor[0],
                        desc.borderColor[1],
                        desc.borderColor[2],
                        desc.borderColor[3],
                    ]
                except (AttributeError, TypeError):
                    pass

                try:
                    samp_info["compare_function"] = str(desc.compareFunction)
                except AttributeError:
                    pass

                samplers.append(samp_info)
        except Exception as e:
            samplers.append({"error": str(e)})

        return samplers

    def _get_stage_cbuffers(self, controller, pipe, stage, reflection):
        """Get constant buffers for a stage from shader reflection"""
        cbuffers = []
        try:
            if not reflection:
                return cbuffers

            for cb in reflection.constantBlocks:
                slot = cb.bindPoint if hasattr(cb, 'bindPoint') else cb.fixedBindNumber
                cb_info = {
                    "slot": slot,
                    "name": cb.name,
                    "byte_size": cb.byteSize,
                    "variable_count": len(cb.variables) if cb.variables else 0,
                    "variables": [],
                }
                if cb.variables:
                    for var in cb.variables:
                        cb_info["variables"].append({
                            "name": var.name,
                            "byte_offset": var.byteOffset,
                            "type": str(var.type.name) if var.type else "",
                        })
                cbuffers.append(cb_info)

        except Exception as e:
            cbuffers.append({"error": str(e)})

        return cbuffers

    def _get_resource_details(self, controller, resource_id):
        """Get details about a resource (texture or buffer)"""
        details = {}

        try:
            resource_name = self.ctx.GetResourceName(resource_id)
            if resource_name:
                details["resource_name"] = resource_name
        except Exception:
            pass

        for tex in controller.GetTextures():
            if tex.resourceId == resource_id:
                details["type"] = "texture"
                details["width"] = tex.width
                details["height"] = tex.height
                details["depth"] = tex.depth
                details["array_size"] = tex.arraysize
                details["mip_levels"] = tex.mips
                details["format"] = str(tex.format.Name())
                details["dimension"] = str(tex.type)
                details["msaa_samples"] = tex.msSamp
                return details

        for buf in controller.GetBuffers():
            if buf.resourceId == resource_id:
                details["type"] = "buffer"
                details["length"] = buf.length
                return details

        return details

    def _get_cbuffer_info(self, controller, pipe, reflection, stage):
        """Get constant buffer information and values"""
        cbuffers = []

        for i, cb in enumerate(reflection.constantBlocks):
            cb_info = {
                "name": cb.name,
                "slot": i,
                "size": cb.byteSize,
                "variables": [],
            }

            try:
                bind = pipe.GetConstantBuffer(stage, i, 0)
                if bind.resourceId != rd.ResourceId.Null():
                    variables = controller.GetCBufferVariableContents(
                        pipe.GetGraphicsPipelineObject(),
                        reflection.resourceId,
                        stage,
                        reflection.entryPoint,
                        i,
                        bind.resourceId,
                        bind.byteOffset,
                        bind.byteSize,
                    )
                    cb_info["variables"] = Serializers.serialize_variables(variables)
            except Exception as e:
                cb_info["error"] = str(e)

            cbuffers.append(cb_info)

        return cbuffers

    def _get_resource_bindings(self, reflection):
        """Get shader resource bindings"""
        resources = []

        try:
            for res in reflection.readOnlyResources:
                resources.append(
                    {
                        "name": res.name,
                        "type": str(res.resType),
                        "binding": res.fixedBindNumber,
                        "access": "ReadOnly",
                    }
                )
        except Exception:
            pass

        try:
            for res in reflection.readWriteResources:
                resources.append(
                    {
                        "name": res.name,
                        "type": str(res.resType),
                        "binding": res.fixedBindNumber,
                        "access": "ReadWrite",
                    }
                )
        except Exception:
            pass

        return resources
